# Rethinking World Models: Turning Intermediate Results into Premises

Anonymous

[Project page](https://3800656636.github.io/rethinking-world-models/) · [Model and training code](research/README.md) · [Paper](paper.pdf) · [LaTeX source](source.zip) · [Evaluation archive](data.zip) · [Data guide](data/README.md)

The state machine turns intermediate predictions into premises. It learns how much to write by comparing downstream prediction errors under alternative memory updates. Internal rounds refine the same world transition.

![State machine](figures/machine.png)

## Results

After one epoch the 1.8M-parameter model solves 328 of 400 generalization tasks. The paired LeWM checkpoint solves 263. These results use the multi-frame protocol on an RTX 4090 D.

| Model | Push-T | Two-Room | Reacher | Cube | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| State machine E1 | 69% | 84% | 93% | 82% | 82.00% |
| State machine E2 | 73% | 87% | 91% | 79% | 82.50% |
| LeWM | 77% | 48% | 97% | 41% | 65.75% |

The interactive page provides matched task outcomes, side-by-side Cube rollouts, distance curves, downloadable pair comparisons and a browser for all paper tables. The data folder holds the corresponding CSV and JSON records. The page loads a local copy of these values from scores.js, including rounded distances for plotting.

## Run the checks

~~~sh
python -m pip install -r requirements.txt
python -m research.smoke
python data/verify.py
~~~

See [research](research/) for independent training, the single-loss frozen-representation predictor, and planning. [Appendix L](data/tables/L1.csv) compares the full training objective to five loss ablations. The [case file](data/loss_cases.csv) includes first hits for these runs. This release contains research code and evaluation data. The original offline videos, pretrained weights and environment runners are external.

## License

The [MIT license](LICENSE) covers the original software in this repository. The paper, figures and evaluation data are separate research materials and are excluded from that software license. Third-party templates and upstream components retain their respective terms.

## Preview and publish

Open index.html directly or run a static server in this directory. All assets use relative links and work offline. To serve with GitHub Pages, place the contents of this directory at the repository root, including .nojekyll, and choose that root as the Pages publishing source. The site requires no build step.

## Paper source

Unzip source.zip into an empty directory and compile main.tex with pdfLaTeX. The package includes the compiled bibliography main.bbl. To regenerate it, run pdfLaTeX, BibTeX on main, and pdfLaTeX twice. The paper uses the [ICML 2026](https://icml.cc/Conferences/2026/AuthorInstructions) preprint style.

## Citation

~~~bibtex
@misc{anonymous2026rethinking,
  title = {Rethinking World Models: Turning Intermediate Results into Premises},
  author = {Anonymous},
  year = {2026},
  url = {https://github.com/3800656636/rethinking-world-models},
  note = {Preprint}
}
~~~
