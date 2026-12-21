# RandVerify　基于性质测试的随机化程序验证

当前研究问题是给定程序和规约，如何从静态语义推导随机验证的误接受上界，并在无法证明全称性质时给出有明确距离定义的统计结论。原有整数数据流、受限 C 和 Python 验证入口保留。

## M4.10　从程序语义到可检验性

[研究报告与使用说明](M4.10.md) · [理论与证明](M4.10-theory.md) · [验证器](verify_property.py) · [静态证据复核](check410.py) · [示例](examples/m410)

`verify_property.py` 将有限域纯函数与规约编译成静态公式。支持自定义断言、索引范围、线性、仿射、单调、幂等、守恒和排序。`verdict` 报告全称证明或反例，`proximity` 单独报告距离。**`FAIL` 与 `EPSILON_CLOSE` 可以同时成立。** 后者不能作为安全放行的依据。

```powershell
python -B verify_property.py examples/m410/diagonal.py --task universal --budget 4
python -B verify_property.py examples/m410/local_checks.py --task universal --delta 1e-6
python -B verify_property.py examples/m410/rare_index.py --property bounds --size 32
python -B audit_m410.py
python -B -m unittest test_m410 -q
```

前三例依次得到 `VALID`、`PROBABLY_VALID`、`FAIL`。第三例在一个模式上越界，精确违反率为 $2^{-30}$，所以还得到 `EPSILON_CLOSE`。本阶段只作小域正确性检查，未测量端到端加速比。

## M4.9　数据流等价性与矩阵、张量验证

[研究报告与复现](M4.9.md) · [数学保证](M4.9-theory.md) · [数据流验证器](verify_flow.py) · [ONNX 整数子图](onnx49.py) · [输入示例](examples/m49)

`verify_flow.py` 静态读取两个固定形状的整数组合程序，验证所有输入上的输出等价性。支持普通多项式、矩阵乘法、批量矩阵乘法、按轴变换和多输出。`--method exact` 请求确定性验证，`--method random` 允许随机验证，`--delta` 指定整次调用的误接受概率上界。

```powershell
python -m pip install -r requirements-flow.txt
python -B verify_flow.py examples/m49/fusion.rv --method random --delta 1e-12
python -B verify_flow.py examples/m49/tensor.rv --method exact
python -B verify_flow.py examples/m49/broken.rv --report failure.json
python -B verify_flow.py examples/m49/broken.rv --replay failure.json
python -B audit_m49.py
```

两个故障命令均应返回 `FAIL` 和退出码 1。支持范围以外的输入返回 `UNKNOWN`。`.rv` 是受限的数学整数语言，不能将结果直接解释为浮点或任意机器字程序的等价性。公开输入包括 93 份 AlphaTensor 分解和 MiniLM 中 36 个量化矩阵乘法节点。不同结构适合不同算法，完整结果含专用确定性对照和单线程 OpenBLAS 性能参照。

## M4.8　结构感知的随机化程序验证

[研究报告](M4.8.md) · [成本与概率保证](M4.8-theory.md) · [验证流程](c48.py) · [独立检查器](check48.py) · [增量会话](session48.py) · [示例](examples/c/m48/dispatch.c)

`--frontend llvm --context structured` 先复核局部非零证书及函数指针目标，再为剩余位置生成精确求解义务。单行差分超过 96 步时只处理当前行。默认 C 组采用随机发现和精确复核。F 组根据累计展开次数决定是否对未检查的行使用独立随机投影。工具要求与 M4.7 相同。

```powershell
python -B verify_c.py examples/c/m48/dispatch.c --frontend llvm --context structured --arm C --explain
python -B verify_c.py examples/c/m48/dispatch.c --frontend llvm --context structured --arm F --delta 1e-12
python -B check48.py m48-example.json examples/c/m48/dispatch.c
python -B audit_m48.py
```

示例获得 4/4 个 LLVM 局部证明，源码结论保留 `UNKNOWN`。历史 40 个任务仍有 2,794/3,328 个位置已证，单轮端到端总时间从 32.77 秒降至 26.98 秒，收益主要来自索引和建模。F 在 45 个真实输入上都完成了精确复核，在 10 个合成输入上自动使用了随机复核。

## M4.7　可独立复核的随机化语义分析

[研究报告](M4.7.md) · [数学保证和文献](M4.7-theory.md) · [四组算法](c47.py) · [独立检查器](check47.py) · [样例](examples/c/m47) · [证书包](m47-certificates.json)

`--frontend llvm --context certified` 在精确基线上增加可复核的形参不动点、范围与非零转移证明。默认 C 组通过随机投影搜索候选，再做精确检查。A 使用显式系数和精确检查。B、D 分别在 A、C 的基础上改用独立随机检查。需要与 M4.6 相同的 LLVM 18 开发工具以及 `llvm-link-18`。

```powershell
python -m pip install -r requirements-clang.txt
python -B verify_c.py examples/c/m47/driver.c examples/c/m47/service.c --frontend llvm --context certified --arm C --explain
python -B check47.py m47-example.json examples/c/m47/driver.c examples/c/m47/service.c --world executable
python -B audit_m47.py
```

开放模型得到 2/3 个局部证明，源码结论保留 `UNKNOWN`。独立重放示例要求显式采用 `main` 为唯一外部入口、无隐藏调用及符号替换的假设，得到 3 个局部证明。60 份归档证书通过了精确重放。真实软件按 C 函数正文去重后，已证组从 562/794 增到 564/794。受控前缀族出现了端到端收益，真实项目上的整体加速仍未确立。

## M4.6　面向内存语义与模块化程序的随机验证

[理论与实验](M4.6.md) · [LLVM 原生分析器](llvm46.cpp) · [示例](examples/c/m46) · [软件配对数据](m46-software.json) · [合成实验](m46-batch.json)

`--frontend llvm --context modular` 自动推导非零前提和仿射返回关系，检查内部函数的调用集合，借助 LLVM MemorySSA 和别名分析传递普通读写证据，直接从循环头和回边生成归纳条件。需要 LLVM 18 的 Clang、opt、clang++、llvm-config 与开发头文件。原有入口保持可用。

```powershell
python -m pip install -r requirements-clang.txt
python -B llvm_native.py
python -B verify_c.py examples/c/m46/modular.c examples/c/m46/loop.c --frontend llvm --context modular --batch random --delta 1e-12 --explain
python -B audit_m46.py
```

示例可获得 5 个局部非零证明，LLVM 入口保留源码结论 `UNKNOWN` 和退出码 2。40 个系统任务中的非常量局部证明从 195/918 增至 383/918，新增证据均来自确定性分析。512 个调用点的合成程序把 1,024 条关系合在一次随机复核中，批检快 4.36 倍，完整 LLVM 分析快约 1.05 倍。

## M4.5　基于关系语义的随机化静态验证

[研究报告及理论证明](M4.5.md) · [多变量示例](examples/c/m45/ledger.c) · [56 个源码配置](m45-relations.json) · [723 个未证位置的证据统计](m45-evidence.json) · [离线复核](audit_m45.py)

新版本在独立符号图上自动发现多变量仿射关系。正式源码验证会检查初始状态、每条回边、函数返回关系和除数安全性。共享图足够稠密时，所有匹配的义务共用一组独立随机权重。`--delta` 指定一次调用的全局误接受上界。

```powershell
python -m pip install -r requirements-clang.txt
python -B verify_c.py examples/c/m45/ledger.c examples/c/m45/account.c examples/c/m45/account.h --entry ledger --unwind 0 --batch random --delta 1e-12 --explain
python -B verify_c.py examples/c/m45/ledger.c examples/c/m45/account.c examples/c/m45/account.h --entry ledger --unwind 2 --batch random -DBROKEN --explain
python -B audit_m45.py
```

第一条验证命令演示两条不变量和 11 个证明义务的联合复核。故障版会输出可在完整内联图上重放的输入。默认 `--batch auto` 用稀疏工作量下界决定是否提前采用随机复核，`--exact` 强制确定性验证，`--discovery off` 关闭多变量发现。

512 对调用的合成实验中，内置前端筛选快 7.29 倍，完整进程快 1.56 倍。Clang 独立进程组未观察到加速。原 40 个系统任务的 LLVM 局部证据数保持 2,605，随机证明仍为 0，整体源码结论保持 `UNKNOWN`。

## M4.4　跨函数的除零证明与随机批量复核

[理论、实验与复现](M4.4.md) · [多文件示例](examples/c/m44) · [逐任务覆盖率](m44-flow.json) · [批量证明数据](m44-batch.json)

源码验证器把纯函数的除数要求传回各调用点，在共享图上发现并复核一批非零关系。每条候选都参加复核。`--delta` 限制一次调用的联合误接受概率。默认 `--batch auto` 在精确系数展开和随机批量复核之间选择，`--exact` 关闭全部概率证明。

```powershell
python -m pip install -r requirements-clang.txt
python -B verify_c.py examples/c/m44/client.c examples/c/m44/charge.c examples/c/m44/charge.h --entry total --batch random --delta 1e-12 --explain
python -B verify_c.py examples/c/m44/client.c examples/c/m44/charge.c examples/c/m44/charge.h --entry total --batch random -DBROKEN --explain
python -B audit_m44.py
```

安全示例通常得到 `PROBABLY_VALID`，故障版得到带重放反例的 `FAIL`。640 个调用点的合成程序上，内置前端筛选快 4.91 倍，整进程快 1.19 倍，Clang 组没有整进程加速。40 个系统任务的非常量局部证明从 101/918 增至 195/918，均由确定性规则完成。LLVM 默认按需构图，`--context direct` 另列有调用者假设的证据，源码结论保持 `UNKNOWN`。

## M4.3　Clang 与 LLVM、关系不变量、函数摘要和 SV-COMP 实验

[研究报告与复现](M4.3.md) · [关系不变量示例](examples/c/m43/affine.c) · [50 项 SV-COMP 数据](m43-svcomp.json) · [摘要对照](m43-summary.json)

`--frontend clang` 用 Clang 预处理并检查类型，生成 LLVM 控制流图，再对受支持的 C 子集生成源码验证条件。`--frontend llvm` 从所有已定义函数的 LLVM 指令提取局部算术证明，始终保留源码结论 `UNKNOWN`。不指定前端时，沿用内置 C 解析器。两种源码入口均支持新增的关系不变量和受限纯函数摘要。

```powershell
python -m pip install -r requirements-clang.txt
python -B verify_c.py examples/c/m43/affine.c --entry compute --frontend clang --unwind 0 --explain
python -B verify_c.py examples/c/m43/usage.c --entry total --frontend clang --explain
python -B audit_m43.py
```

编译器入口需要 Clang 与 opt，测试版本为 18.1.8。Windows 支持使用 WSL Ubuntu 中的 `clang-18` 与 `opt-18`。上述复核命令可以离线使用。运行 `python -B bench_svcomp43.py --out local-svcomp.json` 会下载固定版本的基准并重新测量。

SV-COMP 的 10 个循环可达性任务全部符合预期。40 个系统程序样本的 3,328 个整数除法或取余位置中，2,511 个得到局部非零证明，其中 2,410 个为常量除数。该组样本没有触发随机恒等复核，尚无真实工程上的随机加速证据。

## M4.2　非零证明、循环归纳与多文件 C 静态验证

[方法、实验与适用边界](M4.2.md) · [多文件示例](examples/c/m42/) · [15 个配置](m42-results.json) · [66 文件对照](m42-modules.json)

没有显式非零检查时，验证器可以通过低位余数排除零，或随机重建小多项式并用独立随机点复核。对于具有等式或奇偶不变量的部分循环，一次归纳证明覆盖所有有限执行前缀。C 前端支持显式列出的翻译单元、局部头文件、8、16、32 位整数、定长数组、结构体、受限指针和 `switch`。

```powershell
python -m pip install -r requirements.txt
python -B verify_c.py examples/c/m42/quadratic.c --delta 1e-12 --explain
python -B verify_c.py examples/c/m42/stream.c --explain
python -B verify_c.py examples/c/m42/request.c examples/c/m42/score.c examples/c/m42/rates.h --entry estimate --explain
python -B audit_m42.py
```

最后一条验证命令加上 `-DBROKEN` 会给出除零反例，加上 `-DMISSING_BOUNDS` 则会报告下标未决。`--exact` 关闭随机证明，`--loops bounded` 强制有界展开。当前支持的内存对象有固定大小，尚未建模动态堆和通用指针运算。66 文件的性能实验使用合成程序。

## M4.1　单文件 C 整数除零静态验证

[使用方法、误差证明和单轮实验](C-DIVISION.md) · [验证器](verify_c.py) · [C 示例](examples/c/) · [原始数据](c-results.json)

按 32 位 `int` 和 `unsigned int` 建模。支持纯函数、分支、短路表达式和有界展开的循环。使用非零守卫、代数恒等式和 Z3 位向量求解检查 `/`、`%`、`/=`、`%=`。默认入口为 `main`。前两条验证命令分别演示可复核的错误和修复后的精确证明。

```powershell
python -m pip install -r requirements.txt
python -B verify_c.py examples/c/division.c --explain
python -B verify_c.py examples/c/division.c -DFIXED --explain
python -B verify_c.py examples/c/contract.c --entry compute --exact
python -B verify_c.py examples/c/product.c --delta 1e-12
python -B audit_c.py
```

M4.1 的单文件标量子集未覆盖通用头文件、堆、指针或浮点数。可能的有符号溢出和循环展开不足会阻止安全结论。CBMC 仅用于外部对照。

## 固定源码快照的静态验证

[方法、结论和适用边界](STATIC.md) · [外部规约](examples/shop/all_orders.json) · [静态验证器](static_verify.py) · [真实矩阵内核](static_matrix.py) · [冷启动记录](static-results.json)

给出模块源码和外部函数规约，检查所有满足前提的输入。每次从头解析源码，不导入目标程序，不依赖历史版本。订单案例用归纳法覆盖任意有限长度的订单序列。另一个专用入口从 SymPy 1.14.0 两个稠密矩阵内核的源码检查完整特征多项式。

```powershell
python -m pip install -r requirements-research.txt
python -B static_verify.py examples/shop/all_orders.json --exact --explain
python -B static_verify.py examples/shop/all_orders.json --delta 1e-12
python -B static_matrix.py 20 --method det --delta 1e-12
python -B audit_static.py
```

`VALID` 表示精确证明，`PROBABLY_VALID` 表示受本次联合风险预算约束的通过，`FAIL` 提供可复核的反例，`UNKNOWN` 表示未决。随机性只用于符号公式的恒等测试。

## M2　按验证成本调度与跨版本复用

[单轮数据与局限](M2.md) · [调度、缓存和分离定理](M2-THEORY.md) · [项目示例](examples/shop/project.json) · [调度器](planner.py) · [增量会话](project.py)

单文件默认使用 `adaptive`。按依赖共享划分等式，先尝试精确线性消去，再对稀疏展开和条件化求值做有预算的工作量探测。状态计数无法保证哪一个后端的实际用时更短。`adaptive-exact` 在同一调度后把剩余的随机路线切换为精确展开。`hybrid` 复现 M1 的固定阈值策略。

```powershell
python -m pip install -r requirements-research.txt
python -B verify.py examples/odd_sum.py --delta 1e-12 --explain
python -B project.py examples/shop/project.json --delta 1e-12 --explain
python -B -m unittest -q
python -B audit_m2.py
```

连续编辑时保持同一个会话。下例读取有显式导入关系的三个模块。首次检查产生 13 个条件，修改收款操作后只重查 1 个。恢复原逻辑时复用已有证明。

```python
from pathlib import Path
from project import Session, manifest

modules, entries = manifest(Path("examples/shop/project.json"))
session = Session("1e-12")
first = session.check(modules, entries)
broken = modules["shop.money"].replace("b += amount", "b += amount + 1")
second = session.update({"shop.money": broken})
third = session.update({"shop.money": modules["shop.money"]})
for row in (first, second, third):
    print(row["verdict"], row["submitted"], row["reused"])
```

也可启动 `python -B project.py --jsonl --delta 1e-12`，标准输入每行一个完整 JSON 请求。首行包含 `sources` 字典和 `entries` 数组，后续可只给 `changes`，值为新源码或表示删除的 `null`。相同进程的所有请求共享一次总预算和缓存。每次检查的项目范围由所选入口及其传递依赖确定。进程退出后缓存失效。

```jsonl
{"sources":{"lib":"def twice(x): return x+x","checks":"from lib import twice\ndef verify(x:int): assert twice(x)==2*x"},"entries":["checks.verify"]}
{"changes":{"lib":"def twice(x): return x+x+1"}}
{"changes":{"lib":"def twice(x): return x+x"}}
```

项目模式在显式给出的闭合模块集合中解析命名导入、别名与相对导入。支持定长嵌套元组形参、固定下标和 `range(len(items))`。不解析完整的 Python 包初始化、动态重绑定或可变容器别名。下标和循环边界需要在建图时确定。反例中 `pair[0]` 等名称表示元组叶子。固定版本 SymPy 的跨模块矩阵实验可通过 `session.check({}, ["dm:20:ch"])` 然后 `session.update({}, ["dm:20:all"])` 运行。

[M1 单轮实验与正确性](MILESTONE.md) · [联合误差定理](THEORY.md) · [命令行](verify.py) · [语义分解](hybrid.py) · [归纳规则](induction.py) · [旧版基准](BENCHMARK.md)

## M1　基于语义分解的随机化程序验证

M1 的 `hybrid` 模式将每条验证条件分给随机恒等测试、精确稀疏展开或 SMT。用户提供规约和一次调用的总误接受预算，验证器在读取随机数以前选定路线及随机位宽。一个入口中可以混合不同种类的性质。用 `--explain` 查看每条条件的行号、初始路线、分配的上界和最终状态。

```powershell
python -m pip install -r requirements.txt
python -B verify.py examples/transfer_properties.py --library examples/transfer.py --entry conservation --delta 1e-12 --explain
python -B verify.py examples/settlement.py --delta 1/1000000 --explain
python -B verify.py examples/odd_sum.py --delta 1e-12 --explain
python -B verify.py examples/odd_sum.py --mode deterministic
```

默认预算为 $2^{-64}$，可以用 `--delta` 指定小数、科学计数法或分数。对同一入口内所有随机验证条件，任意一条假条件被概率接受的机会至多为请求值。精确证明时 `error_upper` 为 0。独立启动的多个入口需另行分配总预算。详见[证明和假设](THEORY.md)。

若要复核 20 个基准、使用 cvc5 或验证固定尺寸的 SymPy 矩阵，先安装研究依赖。

```powershell
python -m pip install -r requirements-research.txt
python -B audit.py
python -B verify.py --sympy-ch 6 --delta 1e-12
python -B verify.py examples/settlement.py --mode cvc5
```

## 三分钟运行

在 PowerShell 中进入当前目录。原型用 Python 3.10 及以上版本。Z3 用于精确对照和真实条件复核，本次环境已经安装。fontTools 仅用于真实库示例。重建测试环境时参看 [requirements.txt](requirements.txt)。

```powershell
Set-Location -LiteralPath E:\verification\randverify
python -B verify.py examples/transfer.py
python -B verify.py examples/bug.py
python -B verify.py examples/guarded.py --mode all
python -B verify.py examples/transfer.py --mode exact
python -B verify.py examples/rare64.py --replay examples/rare64-result.json
python -B -m unittest -v
```

`bug.py` 和 `rare64.py` 特意含有错误，进程应返回 1。普通源码模式只读取函数定义，不执行用户模块。单独的 `--sympy-ch` 模式会导入固定版本的 SymPy，并运行已核对指纹的两个库函数。

| 返回值 | 含义 | 退出码 |
|---|---|---|
| `VALID` | 在支持的语义内得到精确结论 | 0 |
| `PROBABLY_VALID` | 全量检查未发现错误，报告单侧误接受上界 | 0 |
| `SAMPLE_PASS` | 只对至少有指定比例错误断言的程序给出误接受界 | 0 |
| `FAIL` | 给出一组具体整数和布尔值，以及实际首先失败的断言位置 | 1 |
| `UNKNOWN` | 不支持的语法、前提不足、预算用尽或求解器无结论 | 2 |
| `SEEDED_PASS` | 以固定种子复现实验，不附概率承诺 | 3 |

在持续集成中，如果策略要求完全证明，应只放行 JSON 的 `VALID`。用 `--out report.json` 保存结果，`--replay report.json` 可在当前版本的同名入口上重新检查一组反例。省略的整数输入取 0，省略的布尔输入取 False。重放时若找不到违例，返回 `UNKNOWN` 并说明旧反例未确认。

## 可以自行编写的规约

```python
def verify(a: int, b: int, amount: int, fast: bool):
    initial = a + b
    if fast:
        a -= amount
        b += amount
    assert a + b == initial, "sum is conserved"
```

- 入口默认名为 `verify`，可用 `--entry` 改名。位置形参可标注 `int`、`bool` 或由这些叶子构成的定长元组，例如 `tuple[int, tuple[int, bool]]`。量化域为数学整数、布尔值和它们的笛卡尔积。输入没有默认的范围限制。如需前置条件，可将断言置于对应的 `if` 中。前置条件不可满足时，蕴含性质会空真，工具没有附加可达性检查。
- 支持整数常量、加减乘、负号、复合赋值、定长元组拆包、嵌套分支、三元表达式、布尔参数、`not`、单个整数比较。入口断言可写整数等式、其他单个比较或布尔条件。可选消息应为字符串字面量。需要合取时可嵌套 `if` 或拆分断言。
- 支持按函数名内联同一文件或 `--library` 文件中的纯函数。辅助函数使用固定位置参数、末尾返回值，或末尾 `if/else` 两分支直接返回。辅助函数不得带断言。入口可以没有返回值。仅入口断言和它们的依赖有验证意义，未引用的库函数不在验证范围内。
- 支持 `for i in range(...)` 的静态整数边界和定长元组的长度，累计展开上限为每个独立编译的函数摘要或入口图 100,000 次。示例见 [settlement.py](examples/settlement.py)。不支持动态范围、`break` 和 `continue`。
- 入口允许一个顶层 `while`。循环体先写一个或多个 `invariant(...)`，再写一个整型 `decreases(...)`。这些是规约标记。循环只可更新已初始化的整数局部变量，出口后至少有一条断言。示例见 [odd_sum.py](examples/odd_sum.py)。失败的归纳条件会产生 `UNKNOWN` 及 `vc_witness`，其中 `loop#` 开头的变量代表假设的循环头状态。工具不自动推断不变量。
- 不支持动态调用、隐式全局数据、用户自定义运算符、内存别名、浮点数、固定字长溢出、除法、取模、递归、任意循环、异常或并发语义。只解释所选定义，假定调用绑定到这些定义，忽略模块顶层重新绑定、装饰器以外的环境效应以及解释器资源耗尽。程序员须保证被建模入口符合这些前提。验证器不是完整的 Python 运行时。
- 例如 `--library` 引入的 fontTools 源码只针对整数坐标验证，结果不可直接套用到浮点坐标。

### 同一份源码，三种规约

下面三条命令都读同一个 [transfer 函数](examples/transfer.py)，选择[规约文件](examples/transfer_properties.py)中的不同入口。M2 默认策略在守恒例中能用线性消去得到精确证明。验证器从显式传入的库文件读取定义，规约中的 Python 导入仅供原生回放使用。

```powershell
python -B verify.py examples/transfer_properties.py --library examples/transfer.py --entry conservation
python -B verify.py examples/transfer_properties.py --library examples/transfer.py --entry no_overdraft
python -B verify.py examples/transfer_properties.py --library examples/transfer.py --entry within_balance
```

| 入口 | 所问的问题 | M1 的 `--mode hybrid` | 加上 `--mode exact` |
|---|---|---|---|
| `conservation` | 任意整数金额、任意开关下，两账户之和是否保持不变 | `PROBABLY_VALID` | `VALID` |
| `no_overdraft` | 转出前余额和转账金额均非负，转出后余额是否非负 | `FAIL` | `FAIL` |
| `within_balance` | 在上一条的条件下，再要求金额不超过余额，转出后余额是否非负 | `VALID` | `VALID` |

第二条的反例是两账户各有 0 元，启用转账并转出 1 元，结果为 $(-1,1)$。原生 Python 也能复现。第三条改变了对调用者的前提，函数依然允许透支。如需函数自己拒绝透支，应保留第二条规约并修改实现。三个入口只检查所写的性质。

## 算法

### 1　将规约转成有向无环图

[前端](frontend.py)为每次赋值分配新节点，将分支合并写成 `if(flag, yes, no)`，保留因果依赖。对断言 $L=R$，取残差 $F=L-R$。断言未执行的分支残差为 0。其他比较或布尔断言使用真假对应的 0、1 残差。为判断全部断言，形式上将断言作为不改变状态的检查点。若一组输入有至少一个残差非零，沿程序顺序遇到的第一个非零残差就是首先失败的断言。

对整数比较，先用独立布尔变量放宽可达分支集合，同时保存原条件。由此得到 $F(x,b)$。这里 $x$ 是整数输入，$b$ 由真实布尔参数和抽象比较的真值组成。每条可行执行都有对应赋值。放宽产生的额外赋值可能不可行。

### 2　一次随机计算覆盖全部布尔赋值

对一条残差构造关于布尔开关的多重线性延拓

\[
H(x,r)=\sum_{b\in\{0,1\}^m} F(x,b)
   \prod_{i:b_i=1}r_i\prod_{i:b_i=0}(1-r_i).
\]

当 $r=b$ 时，$H(x,b)=F(x,b)$。只要某条真实执行出现错误，相应的 $H$ 就不是零多项式。该见证可以只对应一个极少见的开关组合。$r_i$ 是随机整数代数权重，通常不在 $[0,1]$ 中。

实现不会直接生成这 $2^m$ 项。令 $V(v,T,F)$ 表示某节点的加权值，其中 $T,F$ 是已固定为真、假的开关集合。通过以下递推按需计算：

1. 对加减法分别求值并合并。对已固定的开关只取选中的子节点。
2. 对尚未固定的开关 $i$，取 $r_i V(\mathrm{yes},T\cup\{i\},F)+(1-r_i)V(\mathrm{no},T,F\cup\{i\})$。同一个开关在内部再次出现时沿用固定结果。
3. 乘法左右只有在未固定的开关集合不相交时才能直接相乘。若共享开关，先在乘法节点对某个共享开关的两个真值分别递归，再按同样的权重合并。例如左值为 $b$、右值为 $1-b$ 时，真实乘积恒为零，直接乘各自的延拓将错误地产生 $r(1-r)$。
4. 缓存键只保留当前节点依赖的开关。若某个分支选择已经不再影响下游计算，两次递归可以复用相同节点。实际成本与访问的条件化节点数及整数位长有关，最坏情形仍可指数增长。

递推正确性由对分支的和式分组以及对互不相交变量集合的乘积拆分直接得到。所有计算均为整数运算，没有浮点舍入，也没有对某个固定模数取余而丢失非零系数的风险。


### 3　让精确求解器只接收必须判定的部分

- 若一个残差的加权值为零，它通过随机筛查。
- 若加权值非零且只依赖真正的布尔输入，逐个将权重替换为 0 或 1。多重线性保证这两个端点不可能都给出零。最后得到一条具体路径。尝试将部分整数缩小到 0、1、−1，保留仍能触发错误的值。
- 若非零残差引用了抽象比较，则把这些断言组成一个析取的违例查询。沿数据依赖和控制谓词的操作数向后取闭包，恢复真实整数条件。仅让 Z3 判断这个片段是否存在可行反例。`unsat` 只证明送进求解器的那些断言。其余断言保留原有的不确定性。
- 两种反例都必须通过具体布尔值和原始整数条件的正向重算。CLI 重放使用编译后的图，因此仍依赖前端正确性。另有测试把生成的反例送回独立的原生 Python 运行。
- 当精确求解器超时、缺失，或无法在预算内重放反例时，不能给出通过结论。`auto` 可改用另一种后端，否则返回 `UNKNOWN`。

### 4　旧版 `--mode all` 的误接受概率

以下是旧版只针对整体验证结果的界。`adaptive` 和 `hybrid` 模式还提供逐条查看结论时的联合上界，计算方法见 [THEORY.md](THEORY.md)。

对第 $i$ 条断言，设 $d_i$ 是在固定真值后，残差对整数输入的总次数上界，$k_i$ 为它直接或间接依赖的抽象及真实开关总数。前端在加减和分支合并处取次数最大值，在乘法处相加。令 $D=\max_i(d_i+k_i)$。取

\[
w=s+\lceil\log_2(\max(1,D))\rceil,\quad S=\{0,\ldots,2^w-1\}.
\]

每个整数输入和每个开关权重独立均匀取自 $S$。固定一条真实有错的断言。它的延拓在某一真实整数输入及布尔点非零。根据 Schwartz–Zippel 引理，

\[
\Pr[H_i(X,R)=0]\le D/2^w \le 2^{-s}.
\]

全量模式错误接受一个有错的程序，必须至少漏掉这条固定的错误断言。因此不需要再乘以断言数，即便所有断言复用同一组权重。这个界适用于一次运行对预先固定的输入和规约，默认 $s=64$，由 `--bits` 设置。它不表示接受后的后验正确率，也不涵盖程序表示错误、求解器缺陷、超时或刻意依据已知种子挑选输入。数学分析采用理想独立随机模型，实现默认调用系统随机源。

**为什么它能检出罕见分支。** [rare64.py](examples/rare64.py) 中，当且仅当偶数号开关全真、奇数号开关全假，且 $x\ne0$ 时断言失败。均匀随机跑一次布尔路径，在 $x=1$ 时命中率为 $2^{-64}$。加权残差为

\[
x\prod_{i\ {\rm even}}r_i\prod_{j\ {\rm odd}}(1-r_j).
\]

它的次数为 65。采用 71 比特权重，误接受上界为 $65/2^{71}<2^{-64}$。这里极小的是误接受概率。见[一次反例输出](examples/rare64-result.json)。

### 5　可选的性质测试模式

`--mode sample --epsilon 0.01 --delta 0.01` 均匀无放回抽取断言。令 $N$ 为断言条数，若在忽略其他检查点的纯函数语义下，存在至少一个可行输入使某条断言失败，该断言就算一条错误义务。令 $B$ 为错误义务总数，距离定义为 $B/N$。这相当于只允许移除检查点时，消除全部违例所需移除的最小比例。它不等于修改最少多少行实现代码，不等于程序实际运行时的出错频率，也不反映单个错误的严重程度。

若 $B\ge b=\lceil\varepsilon N\rceil$，抽 $q$ 条而未触及任何坏断言的概率至多

\[
\frac{\binom{N-b}{q}}{\binom{N}{q}}.
\]

算法逐项保守向上舍入，直到此界不超过 $\delta/2$，并让代数误差也不超过 $\delta/2$。抽样和权重独立。同一批样本内，固定其中一条错误义务即可应用上述代数界。因此总体错误接受的概率至多 $\delta$。当工程需求是寻找任意孤立错误时，请使用全量模式。

当前版本仍然完整解析源码、建立图并计算度数。抽样节省了后端访问的节点和求解成本，整次执行存在随源码长度增加的前端开销。

## 命令选择

| 参数 | 策略 |
|---|---|
| `--mode adaptive` | M2 默认。精确线性消去、按结构探测代价、随机恒等测试及 SMT 复核 |
| `--mode adaptive-exact` | 保留 M2 调度，用稀疏展开替换剩余随机测试 |
| `--mode hybrid` | M1 策略。逐条分解，按用户指定的总预算做恒等测试，精确展开高重叠等式，由 Z3 处理其余条件 |
| `--mode deterministic` | 相同分解规则，恒等测试组也用精确展开，保留按需 SMT 复核 |
| `--mode cvc5` | 用 cvc5 直接检查完整违例公式 |
| `--mode auto` | 旧版整图策略。若某一乘法的操作数共享至少 6 个布尔开关，先做稀疏精确展开，否则先用随机算法。若预算不足，按需换另一后端或调用 Z3。阈值仅为经验规则。 |
| `--mode all` | 全断言随机筛查，必要时用 Z3 复核真实条件 |
| `--mode sample` | 先按距离承诺抽取断言，再用相同的筛查及复核 |
| `--mode expand` | 精确展开稀疏多项式，按 $b^2=b$ 合并布尔变量，必要时做 SMT 复核 |
| `--mode exact` | 直接查询全部断言的 Z3 违例公式，不做随机筛查 |
| `--max-states` | 默认 500,000。随机后端限制缓存及工作栈大小，展开后端限制项运算预算，两种计数单位不同。 |
| `--timeout-ms` | SMT 核心求解时间预算，默认 5,000 ms，不包含所有预处理和销毁开销 |
| `--seed` | 仅旧版 all、sample 和 auto 支持，固定伪随机种子不附概率承诺 |

精确展开可能产生指数个单项式。随机计算在乘法两端共享大量开关时也可能需要指数级条件化。整数变得很长，或反例需要多次重新求值时，耗时也会增加。算法对单个程序不保证一定更快。

## 相关工作与本次设计

随机解释中执行两侧分支并在汇合点混合数值的思想已有先例。[Gulwani 与 Necula，POPL 2003](https://people.eecs.berkeley.edu/~necula/Papers/rand_popl03.pdf) 误差证明使用经典的多项式恒等测试。[Schwartz，1980](https://pages.cs.wisc.edu/~cs787-1/Schwartz1980.pdf) 对可分解子图进行加权求和、相乘的思路与代数模型计数有关。[Kimmig、Van den Broeck 与 De Raedt](https://web.cs.ucla.edu/~guyvdb/papers/KimmigAMC12.pdf)

这个原型将相关开关的条件化、乘法共享变量拆分、断言依赖切片、数值条件的选择性 SMT 复核和反例恢复组合在一个流程中。这里给出的是可检验的算法设计和实现，尚未通过系统查新确认其论文级新颖性。
