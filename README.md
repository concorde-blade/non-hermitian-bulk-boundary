# Boundary coupling and conditional response in non-Hermitian chains

[中文说明](README_CN.md) · [Citation](CITATION.cff) · [File checksums](SHA256SUMS.txt)

Two numerical probes: a one-way link between open chains, and conditional response under imperfect monitoring. A small full-Fock-space comparison tests the response calculation. These are exploratory scripts, not a proof of a general bulk-boundary correspondence.

## Selected materials

- [Boundary scan · 边界扫描](src/check_termination.py)
- [Disordered receiver · 无序接收端](src/check_disordered_receiver.py)
- [Conditional response · 条件响应](src/conditional_response.py)
- [Fock check · 独立对照](src/exact_fock_check.py)

## Run

Use a fresh Python environment and a disposable working copy: scripts may regenerate output files. Commands start at the repository root.

```sh
python3 -m pip install numpy scipy
python3 src/check_termination.py
python3 src/exact_fock_check.py
```

## Research record

Research snapshot, not a peer-reviewed publication. Methods, code and writing were prepared with AI assistance. Cite `concorde-blade`, this repository and the exact commit used. No priority claim is implied. The checksums identify the archived inputs and results, not a guarantee of scientific correctness.
