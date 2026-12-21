// LLVM 18 use facts for M4.8. Included inside Unit (llvm46.cpp).
// The producer and checker compute their own sets. The native code exports
// immediate value-flow edges, not a guessed callee at an indirect call.
SmallPtrSet<Function *, 32> Indexed48;

List pointerFacts() {
  DenseMap<Value *, unsigned> Number;
  SmallVector<Value *, 64> Queue;
  std::map<std::pair<FunctionType *, unsigned>, unsigned> Signatures;
  auto signature = [&](FunctionType *T, unsigned CC) {
    return Signatures.emplace(std::make_pair(T, CC), Signatures.size()).first->second;
  };
  auto intern = [&](Value *V) {
    auto It = Number.try_emplace(V, Queue.size());
    if (It.second) Queue.push_back(V);
    return It.first->second;
  };
  // A mutable slot is closed only if all pointer stores are enumerated
  // and the address itself is never forwarded or exposed.
  auto slot = [](Value *V) {
    auto *G = dyn_cast<GlobalVariable>(V);
    return G && G->hasLocalLinkage() && G->hasInitializer() &&
           !G->isExternallyInitialized() && !G->isThreadLocal() &&
           G->getAddressSpace() == 0 && !G->isConstant() &&
           G->getValueType()->isPointerTy() &&
           G->getValueType()->getPointerAddressSpace() == 0;
  };
  for (auto &F : M)
    if (!F.isDeclaration() && !F.use_empty() && F.hasAddressTaken())
      intern(&F);

  List Rows;
  unsigned Work = 0;
  for (unsigned I = 0; I < Queue.size(); ++I) {
    if (Queue.size() > 50000) return {};
    Value *V = Queue[I];
    List Edges, Calls;
    std::string Kind, Root, Blocked;
    int64_t Sig = -1;
    unsigned Inputs = 1;
    if (auto *F = dyn_cast<Function>(V)) {
      Kind = "function";
      Root = F->getName().str();
      Inputs = 0;
      Sig = signature(F->getFunctionType(), F->getCallingConv());
      if (F->isVarArg()) Blocked = "variadic";
    } else if (auto *P = dyn_cast<PHINode>(V)) {
      Kind = "phi";
      Inputs = 0;
      for (auto &In : P->incoming_values())
        Inputs += !isa<ConstantPointerNull>(In.get());
    } else if (isa<SelectInst>(V)) {
      Kind = "select";
      auto *S = cast<SelectInst>(V);
      Inputs = !isa<ConstantPointerNull>(S->getTrueValue()) +
               !isa<ConstantPointerNull>(S->getFalseValue());
    } else if (auto *A = dyn_cast<Argument>(V)) {
      Kind = A->getParent()->hasLocalLinkage() ? "argument" : "public-argument";
      Inputs = A->getParent()->getNumUses();
    } else if (auto *Arr = dyn_cast<ConstantArray>(V)) {
      Kind = "initializer";
      Inputs = Arr->getNumOperands();
    } else if (slot(V)) {
      Kind = "slot";
      Inputs = !isa<ConstantPointerNull>(cast<GlobalVariable>(V)->getInitializer());
    } else if (isa<GlobalVariable>(V)) Kind = "constant";
    else if (isa<GEPOperator>(V)) Kind = "element";
    else if (isa<LoadInst>(V)) Kind = "load";
    else return {};

    for (Use &U : V->uses()) {
      if (++Work > 200000) return {};
      auto *Y = U.getUser();
      // Table addresses must not escape. Accept only ordinary loads from
      // private constant objects, indexed arrays or closed scalar slots.
      if (Kind == "constant" || Kind == "element" || Kind == "slot") {
        if (auto *S = dyn_cast<StoreInst>(Y); S && Kind == "slot" &&
            S->isSimple() && U.getOperandNo() == StoreInst::getPointerOperandIndex() &&
            S->getValueOperand()->getType() == cast<GlobalVariable>(V)->getValueType()) {
          Inputs += !isa<ConstantPointerNull>(S->getValueOperand());
          continue;
        }
        if (auto *L = dyn_cast<LoadInst>(Y); L && L->isSimple() &&
            L->getPointerOperand() == V && L->getType()->isPointerTy() &&
            L->getType()->getPointerAddressSpace() == 0) {
          Edges.push_back(intern(L));
          continue;
        }
        auto *G = dyn_cast<GEPOperator>(Y);
        auto *GV = dyn_cast<GlobalVariable>(V);
        if (G && GV && G->getPointerOperand() == V &&
            G->getSourceElementType() == GV->getValueType() &&
            G->isInBounds() && G->getNumIndices() == 2 &&
            G->getResultElementType()->isPointerTy() &&
            isa<ConstantInt>(G->getOperand(1)) &&
            cast<ConstantInt>(G->getOperand(1))->isZero()) {
          Edges.push_back(intern(Y));
          continue;
        }
        Blocked = Kind == "slot" ? "slot-escape" : "table-escape";
        continue;
      }
      if (slot(Y)) {
        Edges.push_back(intern(Y));
        continue;
      }
      if (auto *S = dyn_cast<StoreInst>(Y); S && S->isSimple() &&
          U.getOperandNo() == 0 && slot(S->getPointerOperand())) {
        Edges.push_back(intern(S->getPointerOperand()));
        continue;
      }
      if (isa<ICmpInst>(Y)) continue;
      if (auto *GV = dyn_cast<GlobalVariable>(Y); GV && GV->hasLocalLinkage() &&
          GV->hasDefinitiveInitializer() && GV->isConstant() &&
          GV->getAddressSpace() == 0 && GV->getInitializer() == V) {
        Edges.push_back(intern(GV));
        continue;
      }
      if (auto *Arr = dyn_cast<ConstantArray>(Y);
          Arr && Arr->getType()->getElementType()->isPointerTy()) {
        Edges.push_back(intern(Arr));
        continue;
      }
      if (isa<PHINode>(Y) || (isa<SelectInst>(Y) && U.getOperandNo() != 0)) {
        Edges.push_back(intern(Y));
        continue;
      }
      if (auto *C = dyn_cast<CallInst>(Y); C && !C->hasOperandBundles()) {
        if (C->isCallee(&U) && !C->getFunctionType()->isVarArg()) {
          auto *Caller = C->getFunction();
          Indexed48.insert(Caller);
          Calls.push_back(List{Caller->getName().str(), Id[C],
                          signature(C->getFunctionType(), C->getCallingConv()),
                          C->getCalledFunction() == nullptr});
          continue;
        }
        Function *G = C->getCalledFunction();
        if (G && !G->isDeclaration() && G->getName() != "main" &&
            (G->hasLocalLinkage() || G->hasExternalLinkage()) && C->isArgOperand(&U) &&
            directUses(*G)) {
          unsigned Arg = C->getArgOperandNo(&U);
          Argument *A = G->getArg(Arg);
          if (!A->hasByValAttr() && !A->hasInAllocaAttr() && !A->hasPreallocatedAttr() &&
              !C->isByValArgument(Arg) && !C->paramHasAttr(Arg, Attribute::InAlloca) &&
              !C->paramHasAttr(Arg, Attribute::Preallocated)) {
            Edges.push_back(intern(A));
            continue;
          }
        }
        Blocked = !G ? "indirect-argument" : G->isDeclaration() ? "external-argument"
                  : G->isVarArg() ? "variadic-argument" : "untracked-argument";
      } else if (auto *S = dyn_cast<StoreInst>(Y)) {
        Value *Base = getUnderlyingObject(S->getPointerOperand());
        Blocked = isa<Argument>(Base) ? "argument-store" :
                  isa<CallBase>(Base) ? "returned-object-store" :
                  isa<GlobalVariable>(Base) ? "global-store" :
                  isa<AllocaInst>(Base) ? "stack-store" : "other-store";
      } else if (isa<GlobalVariable>(Y)) Blocked = "global-escape";
      else if (isa<ReturnInst>(Y)) Blocked = "returned";
      else Blocked = "other-use";
    }
    Rows.push_back(Record{{"kind",Kind},{"root",Root},{"signature",Sig},
                          {"inputs",Inputs},{"blocked",Blocked},
                          {"edges",std::move(Edges)},{"ends",std::move(Calls)}});
  }
  return Rows;
}
