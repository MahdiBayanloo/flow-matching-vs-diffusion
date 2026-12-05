# Publication checklist

1. Review the original and new code; confirm permissions and license with your collaborator and course. Keep the repository private until resolved.
2. Create an empty GitHub repository named `flow-matching-vs-diffusion` (no auto-generated README or license).
3. From the extracted repository root:

```bash
git init
git add .
git commit -m "Prepare reproducible generative modeling research repository"
git branch -M main
git remote add origin https://github.com/mahdibayanloo/flow-matching-vs-diffusion.git
git push -u origin main
```

4. Check the Actions CPU tests. Enable Settings → Pages → Build and deployment → GitHub Actions, then run Publish demo manually. Once published and verified, expected demo URL: `https://mahdibayanloo.github.io/flow-matching-vs-diffusion/`. Verify Pages visibility and publication permissions first.
5. Add the repository and live demo links to your portfolio after verifying them. Suggested repo topics: flow-matching, diffusion-models, pytorch, generative-models, scientific-machine-learning, stochastic-processes, numerical-methods, reproducibility.

## Portfolio copy
**Flow Matching vs. Diffusion — Scientific Generative Modeling**
Implemented a shared PyTorch framework for conditional flow matching and denoising diffusion, comparing model capacity, sample quality, and numerical sampling costs on synthetic distributions and MNIST. Developed analytical sampler tests, controlled experiments, and statistical evaluation. Joint course research at Freie Universität Berlin; implementation and experiments by Mahdi Bayanloo, theoretical work by Ceren Ayeri.

```html
<a href="https://github.com/mahdibayanloo/flow-matching-vs-diffusion">Source code</a>
<a href="https://mahdibayanloo.github.io/flow-matching-vs-diffusion/">Interactive demo</a>
```

## CV bullets (original completed project)
- Implemented and evaluated flow matching and DDPM with shared PyTorch MLP/U-Net backbones, comparing sample fidelity, architecture capacity and numerical sampling budgets on 2D distributions and MNIST.
- Developed analytical Gaussian sampler tests and reproducible experiments using sliced Wasserstein distance, MMD and classifier-feature Fréchet distance; investigated variance loss in strided reverse diffusion.

After personally reviewing and running the new extension, you can separately describe the synthetic periodic-angle benchmark; do not imply a completed alanine-dipeptide study.
