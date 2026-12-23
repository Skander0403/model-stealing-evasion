# Model Stealing & Evasion
Black-box Fashion-MNIST model behind an API.
- stealing: recover softmax outputs via +-1 pixel perturbation queries, log-prob averaging (score 86)
- evasion: surrogate ensemble on stolen soft labels + momentum BIM / C&W attacks, eps binary search
