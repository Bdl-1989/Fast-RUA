<div align="center">

# <img src="assets/logo.svg" width="32" height="42" align="absmiddle" alt="" /> Fast-RUA: Post-Training a Real-Time Robot-Use Agent

Official repository for **["Fast-RUA: Post-Training a Real-Time Robot-Use Agent"](https://arxiv.org/abs/2612.06021)**.

[![arXiv: 2612.06021](assets/badges/arxiv.svg)](https://arxiv.org/abs/2612.06021)
[![Project Page](assets/badges/project-page.svg)](https://roboterax.github.io/Fast-RUA/)

</div>

## News

- **[2026-12-04]** Our [paper](https://arxiv.org/abs/2612.06021) and [project page with real-world robot demos](https://roboterax.github.io/Fast-RUA/) are now available. **Code coming soon.**

## Overview

We introduce **Fast-RUA**, a locally deployable robot-use agent built on an open-source Qwen model.
Fast-RUA combines dedicated **3D perception tools**, **supervised fine-tuning on concise expert traces**, and **reinforcement learning in simulation** to make robot-use decisions in real time.

- **Real-time decisions.** The agent produces tool calls in less than one second.
- **Efficient post-training.** The LIBERO training curve reaches **88.76%** success after **30 RL updates in about 10 hours**.
- **Zero-shot transfer.** On held-out RoboLab tasks, LIBERO RL improves success from **42.1% after SFT to 50.8%**. Fast-RUA also transfers zero-shot to long-horizon, real-world tasks.

<p align="center">
  <a href="https://roboterax.github.io/Fast-RUA/assets/paper/fast-rua-overview.webp"><img src="https://roboterax.github.io/Fast-RUA/assets/paper/fast-rua-overview.webp" alt="Fast-RUA overview: simulation post-training, efficient robot-use decisions, and transfer to a physical robot." width="100%"></a>
</p>

See the [project page](https://roboterax.github.io/Fast-RUA/) for the method, experiments, and robot demonstrations.

## Code Release

**Code coming soon...**

## Citation

If you find Fast-RUA useful in your research, please cite our [paper](https://arxiv.org/abs/2612.06021)
([BibTeX](CITATION.bib)):

```bibtex
@misc{guo2026fastrua,
  title = {Fast-RUA: Post-Training a Real-Time Robot-Use Agent},
  author = {Yanjiang Guo and Haodong Yan and Zhide Zhong and Tun Ban and
            Xiang Ji and Chenxin Liu and Yichen Liu and Qingzhou Lu and
            Yibo Ma and Chengming Shi and Qingyuan Yang and Puzhen Yuan and
            Shunkai Zhou and Xiang Zhu and Haoang Li and Jianyu Chen},
  year = {2026},
  eprint = {2612.06021},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  url = {https://arxiv.org/abs/2612.06021}
}
```
