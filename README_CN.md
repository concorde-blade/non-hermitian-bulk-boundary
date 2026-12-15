# 非厄米体边对应与边界耦合

[English](README.md) · [引用信息](CITATION.cff)

两组探索性计算分别考察单向边界耦合、无序接收链和有限效率监测下的条件响应。小系统的 Fock 空间演化用于独立对照。脚本输出数值而非普适体边对应定理。

## 阅读与复算

- [Boundary scan · 边界扫描](src/check_termination.py)
- [Disordered receiver · 无序接收端](src/check_disordered_receiver.py)
- [Conditional response · 条件响应](src/conditional_response.py)
- [Fock check · 独立对照](src/exact_fock_check.py)

请在独立的 Python 环境、仓库副本的根目录中运行；部分脚本会覆盖生成数据。

```sh
python3 -m pip install numpy scipy
python3 src/check_termination.py
python3 src/exact_fock_check.py
```

本仓库是 AI 辅助研究的阶段性记录，未经同行评议，不主张已确认首创。引用时请注明 `concorde-blade`、仓库名与所用提交的完整哈希。
