// Read-only LLVM 18 sidecar for a verified mem2reg module. No IR rewriting.
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/MemorySSA.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Verifier.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/SourceMgr.h"
#include <map>
#include <set>
using namespace llvm;

namespace {
using Record = json::Object;
using List = json::Array;

bool directUses(Function &F) {
  if (F.isVarArg() || F.use_empty())
    return false;
  for (Use &U : F.uses()) {
    auto *C = dyn_cast<CallInst>(U.getUser());
    if (!C || &U != &C->getCalledOperandUse() || C->getCalledFunction() != &F ||
        C->getFunctionType() != F.getFunctionType() || C->hasOperandBundles() ||
        C->getCallingConv() != F.getCallingConv())
      return false;
  }
  return true;
}

bool word(Type *T) { return T->isIntegerTy(32) || T->isIntegerTy(64); }

// Only allow spans on which an SSA pointer/value cannot have been redefined.
bool span(Instruction *A, Instruction *B, DominatorTree &DT) {
  if (!A || !DT.dominates(A, B) || A == B)
    return false;
  if (A->getParent() == B->getParent())
    return true;
  SmallPtrSet<BasicBlock *, 16> active;
  unsigned work = 0;
  auto recurse = [&](auto &self, BasicBlock *X) -> bool {
    if (X == A->getParent())
      return true;
    if (++work > 64 || !active.insert(X).second || pred_empty(X))
      return false;
    for (auto *P : predecessors(X))
      if (!self(self, P))
        return false;
    active.erase(X);
    return true;
  };
  return recurse(recurse, B->getParent());
}

struct Location {
  unsigned Param;
  int64_t Offset;
};

std::optional<Location> cell(Value *P, const DataLayout &DL) {
  if (P->getType()->getPointerAddressSpace() != 0)
    return std::nullopt;
  int64_t Off;
  auto *A = dyn_cast<Argument>(GetPointerBaseWithConstantOffset(P, Off, DL, false));
  if (!A || A->hasByValAttr() || A->hasInAllocaAttr() || A->hasPreallocatedAttr() ||
      A->getType()->getPointerAddressSpace() != 0)
    return std::nullopt;
  return Location{A->getArgNo(), Off};
}

bool matches(CallInst *C, Location L, Value *P, const DataLayout &DL) {
  auto *F = C->getCalledFunction();
  if (!F || !F->hasLocalLinkage() || F->isVarArg() || C->hasOperandBundles() ||
      C->getFunctionType() != F->getFunctionType() || C->isByValArgument(L.Param) ||
      C->paramHasAttr(L.Param, Attribute::InAlloca) ||
      C->paramHasAttr(L.Param, Attribute::Preallocated) ||
      P->getType()->getPointerAddressSpace() != 0)
    return false;
  int64_t A, B;
  auto *X = GetPointerBaseWithConstantOffset(C->getArgOperand(L.Param), A, DL, false);
  auto *Y = GetPointerBaseWithConstantOffset(P, B, DL, false);
  return X == Y && !isa<UndefValue>(X) && (__int128)A + L.Offset == B;
}

struct Unit {
  Module &M;
  FunctionAnalysisManager &FAM;
  const DataLayout &DL;
  DenseMap<Instruction *, unsigned> Id;
  DenseMap<BasicBlock *, unsigned> Block;
  DenseMap<Function *, StoreInst *> Writers;
  DenseMap<Function *, SmallVector<LoadInst *, 4>> EntryReads;
  SmallPtrSet<Function *, 32> Wanted;
  unsigned StrictStores = 0, Clobbers = 0, Reads = 0, EqualLoads = 0, Calls = 0,
           LiteralPhis = 0, Refused = 0, NoAlias = 0, EntryMatches = 0;
  Unit(Module &M, FunctionAnalysisManager &FAM) : M(M), FAM(FAM), DL(M.getDataLayout()) {}

  void index() {
    for (auto &F : M) {
      if (F.isDeclaration()) continue;
      unsigned B = 0, N = 0;
      for (auto &BB : F) Block[&BB] = B++;
      StoreInst *Write = nullptr;
      bool Simple = F.hasLocalLinkage() && F.size() == 1 &&
                    isa<ReturnInst>(F.front().getTerminator());
      for (auto &I : instructions(F)) {
        Id[&I] = N++;
        switch (I.getOpcode()) {
        case Instruction::SDiv: case Instruction::UDiv:
        case Instruction::SRem: case Instruction::URem:
          Wanted.insert(&F);
          break;
        }
        if (auto *S = dyn_cast<StoreInst>(&I)) {
          if (Write || !S->isSimple() || !word(S->getValueOperand()->getType()) ||
              !cell(S->getPointerOperand(), DL)) Simple = false;
          Write = S;
        } else if (I.mayReadOrWriteMemory() || isa<CallBase>(I) || isa<FenceInst>(I))
          Simple = false;
      }
      if (Simple && Write) Writers[&F] = Write;
    }
    // Expand only the immediate callers and local helpers of arithmetic sites.
    SmallVector<Function *, 32> roots(Wanted.begin(), Wanted.end());
    for (auto *F : roots) {
      for (auto *U : F->users())
        if (auto *C = dyn_cast<CallInst>(U)) Wanted.insert(C->getFunction());
      for (auto &I : instructions(F))
        if (auto *C = dyn_cast<CallInst>(&I))
          if (auto *G = C->getCalledFunction(); G && G->hasLocalLinkage() && !G->isDeclaration())
            Wanted.insert(G);
    }
    for (auto *F : Wanted) {
      if (!F->hasLocalLinkage()) continue;
      auto &MSSA = FAM.getResult<MemorySSAAnalysis>(*F).getMSSA();
      for (auto &I : instructions(F)) {
        auto *L = dyn_cast<LoadInst>(&I);
        if (!L || !L->isSimple() || !word(L->getType()) || !cell(L->getPointerOperand(), DL))
          continue;
        auto *MA = MSSA.getMemoryAccess(L);
        if (MA && MSSA.isLiveOnEntryDef(MSSA.getWalker()->getClobberingMemoryAccess(MA)))
          EntryReads[F].push_back(L);
      }
    }
  }

  // A formal's entry memory can be instantiated only from a proved caller store.
  void atCall(CallInst *C, AAResults &AA, List &Inputs) {
    auto *F = C->getCalledFunction();
    if (!F || !EntryReads.count(F)) return;
    for (auto *Read : EntryReads[F]) {
      auto Slot = *cell(Read->getPointerOperand(), DL);
      unsigned Steps = 0;
      SmallVector<StoreInst *, 8> Later;
      for (Instruction *J = C->getPrevNode(); J && ++Steps <= 64; J = J->getPrevNode()) {
        if (isa<FenceInst>(J) || J->isAtomic() || J->isVolatile() || isa<CallBase>(J)) break;
        if (!J->mayWriteToMemory()) continue;
        auto *S = dyn_cast<StoreInst>(J);
        if (!S || !S->isSimple()) break;
        if (S->getValueOperand()->getType() == Read->getType() &&
            matches(C, Slot, S->getPointerOperand(), DL)) {
          if (!llvm::all_of(Later, [&](auto *Other) {
                return AA.alias(MemoryLocation::get(S), MemoryLocation::get(Other)) ==
                       AliasResult::NoAlias;
              }))
            break;
          NoAlias += Later.size();
          Inputs.push_back(List{Id[C], Id[Read], Id[S], Slot.Param, Slot.Offset});
          ++EntryMatches;
          break;
        }
        Later.push_back(S);
      }
    }
  }

  void memory(Function &F, Record &R) {
    auto &AA = FAM.getResult<AAManager>(F);
    auto &DT = FAM.getResult<DominatorTreeAnalysis>(F);
    auto &MS = FAM.getResult<MemorySSAAnalysis>(F).getMSSA();
    List Facts, Inputs, Slots;
    DenseMap<MemoryAccess *, SmallVector<LoadInst *, 4>> Prior;
    for (auto *Read : EntryReads[&F]) {
      auto S = *cell(Read->getPointerOperand(), DL);
      Slots.push_back(List{Id[Read], S.Param, S.Offset});
    }
    for (auto &I : instructions(F)) {
      if (!DT.isReachableFromEntry(I.getParent())) continue;
      if (auto *C = dyn_cast<CallInst>(&I)) atCall(C, AA, Inputs);
      auto *L = dyn_cast<LoadInst>(&I);
      if (!L || !word(L->getType())) continue;
      if (!L->isSimple() || isa<UndefValue>(L->getPointerOperand())) {
        ++Refused;
        continue;
      }
      auto *MA = MS.getMemoryAccess(L);
      if (!MA) continue;
      ++Reads;
      auto *Cl = MS.getWalker()->getClobberingMemoryAccess(MA);
      auto Loc = MemoryLocation::get(L);
      if (auto *D = dyn_cast<MemoryDef>(Cl)) {
        Instruction *W = D->getMemoryInst();
        if (W) ++Clobbers;
        if (auto *S = dyn_cast_or_null<StoreInst>(W);
            S && S->isSimple() && S->getValueOperand()->getType() == L->getType() &&
            span(S, L, DT) && AA.alias(Loc, MemoryLocation::get(S)) == AliasResult::MustAlias) {
          Facts.push_back(List{Id[L], "store", Id[S]});
          ++StrictStores;
          continue;
        }
        if (auto *C = dyn_cast_or_null<CallInst>(W); C && span(C, L, DT)) {
          auto *G = C->getCalledFunction();
          if (G && Writers.count(G)) {
            StoreInst *Store = Writers[G];
            auto Slot = *cell(Store->getPointerOperand(), DL);
            if (Store->getValueOperand()->getType() == L->getType() &&
                matches(C, Slot, L->getPointerOperand(), DL)) {
              Facts.push_back(List{Id[L], "effect", Id[C], Id[Store], Slot.Param, Slot.Offset});
              ++Calls;
              continue;
            }
          }
        }
      }
      if (auto *Phi = dyn_cast<MemoryPhi>(Cl)) {
        bool Good = Phi->getNumIncomingValues() > 0;
        int64_t Off = 0;
        Value *Base = GetPointerBaseWithConstantOffset(L->getPointerOperand(), Off, DL, false);
        Good &= isa<Argument>(Base) ||
                (isa<AllocaInst>(Base) && cast<AllocaInst>(Base)->isStaticAlloca());
        for (unsigned k = 0; Good && k < Phi->getNumIncomingValues(); ++k) {
          auto *D = dyn_cast<MemoryDef>(Phi->getIncomingValue(k));
          auto *S = D ? dyn_cast_or_null<StoreInst>(D->getMemoryInst()) : nullptr;
          auto *V = S ? dyn_cast<ConstantInt>(S->getValueOperand()) : nullptr;
          int64_t At = 0;
          Good = S && S->isSimple() && V && !V->isZero() && V->getType() == L->getType() &&
                 GetPointerBaseWithConstantOffset(S->getPointerOperand(), At, DL, false) == Base &&
                 At == Off && AA.alias(Loc, MemoryLocation::get(S)) == AliasResult::MustAlias;
        }
        if (Good) {
          Facts.push_back(List{Id[L], "all-stores-nonzero"});
          ++LiteralPhis;
          continue;
        }
      }
      auto &Set = Prior[Cl];
      for (auto *P : reverse(Set)) {
        if (P->getType() == L->getType() && span(P, L, DT) &&
            AA.alias(Loc, MemoryLocation::get(P)) == AliasResult::MustAlias) {
          Facts.push_back(List{Id[L], "reload", Id[P]});
          ++EqualLoads;
          break;
        }
      }
      if (Set.size() == 16) Set.erase(Set.begin());
      Set.push_back(L);
    }
    R["memory"] = std::move(Facts);
    R["inputs"] = std::move(Inputs);
    R["entry"] = std::move(Slots);
  }

  void loops(Function &F, Record &R) {
    auto &LI = FAM.getResult<LoopAnalysis>(F);
    List Result;
    for (auto *L : LI) {
      if (!L->isInnermost() || L->getNumBlocks() > 64) continue;
      auto *H = L->getHeader();
      auto *Pre = L->getLoopPredecessor();
      if (!Pre || H->phis().empty()) continue;
      List Blocks;
      for (auto *B : L->blocks()) Blocks.push_back(Block[B]);
      Result.push_back(Record{{"header",Block[H]},{"pre",Block[Pre]},{"blocks",std::move(Blocks)}});
    }
    R["loops"] = std::move(Result);
  }

  #include "llvm48.inc"

  void emit() {
    auto PointerFacts = pointerFacts();
    List Functions;
    unsigned Indirect = 0, Assembly = !M.getModuleInlineAsm().empty();
    for (auto &F : M) {
      if (F.isDeclaration()) continue;
      bool Direct = directUses(F);
      std::set<std::string> Targets;
      List Sites;
      for (auto &I : instructions(F)) {
        switch (I.getOpcode()) {
        case Instruction::SDiv: case Instruction::UDiv:
        case Instruction::SRem: case Instruction::URem: {
          auto *K = dyn_cast<ConstantInt>(I.getOperand(1));
          auto *T = dyn_cast<IntegerType>(I.getType());
          Sites.push_back(List{I.getOpcodeName(), T ? T->getBitWidth() : 0,
                               K ? (K->isZero() ? 0 : 1) : -1});
          break;
        }
        }
        auto *C = dyn_cast<CallBase>(&I);
        if (!C) continue;
        if (C->isInlineAsm()) ++Assembly;
        else if (auto *G = C->getCalledFunction()) {
          if (!G->isDeclaration()) Targets.insert(G->getName().str());
        } else ++Indirect;
      }
      List Edges;
      for (const auto &Name : Targets) Edges.push_back(Name);
      Record R{{"name",F.getName().str()}, {"closed",Direct && F.hasLocalLinkage()},
               {"direct",Direct}, {"address_taken",F.hasAddressTaken()},
               {"calls",std::move(Edges)}, {"sites48",std::move(Sites)},
               {"uses",F.getNumUses()}};
      if (Writers.count(&F)) {
        auto *S = Writers[&F];
        auto Slot = *cell(S->getPointerOperand(), DL);
        R["writer"] = List{Id[S],Slot.Param,Slot.Offset};
      }
      if (Wanted.count(&F) || Indexed48.count(&F)) {
        List Ops, Sizes;
        for (auto &BB : F) {
          Sizes.push_back((int64_t)BB.size());
          for (auto &I : BB) Ops.push_back(I.getOpcodeName());
        }
        R["opcodes"] = std::move(Ops);
        R["blocks"] = std::move(Sizes);
        if (Wanted.count(&F)) {
          memory(F, R);
          loops(F, R);
        }
      }
      Functions.push_back(std::move(R));
    }
    Record Stats{{"indirect",Indirect},{"asm",Assembly},
                 {"loads",Reads},{"clobbers",Clobbers},{"must_stores",StrictStores},
                 {"reloads",EqualLoads},{"effects",Calls},{"nonzero_joins",LiteralPhis},
                 {"entry_matches",EntryMatches},{"noalias_skips",NoAlias},{"nonplain",Refused},
                 {"analyzed",(int64_t)Wanted.size()}};
    outs() << json::Value(Record{{"functions",std::move(Functions)},{"stats",std::move(Stats)},
                                 {"pointer48",std::move(PointerFacts)}});
  }
};
} // namespace

int main(int argc, char **argv) {
  if (argc != 2) return 2;
  LLVMContext C;
  SMDiagnostic E;
  auto M = parseIRFile(argv[1], E, C);
  if (!M || verifyModule(*M, &errs())) return 3;
  LoopAnalysisManager LAM;
  FunctionAnalysisManager FAM;
  CGSCCAnalysisManager CGAM;
  ModuleAnalysisManager MAM;
  PassBuilder PB;
  PB.registerModuleAnalyses(MAM);
  PB.registerCGSCCAnalyses(CGAM);
  PB.registerFunctionAnalyses(FAM);
  PB.registerLoopAnalyses(LAM);
  PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);
  Unit U(*M, FAM);
  U.index();
  U.emit();
}
