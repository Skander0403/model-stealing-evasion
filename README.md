# Model Stealing & Evasion
Black-box Fashion-MNIST model behind an API.
- stealing: recover softmax outputs via +-1 pixel perturbation queries, log-prob averaging (score 86)
- evasion: surrogate ensemble on stolen soft labels + momentum BIM / C&W attacks, eps binary search

## License
All rights reserved. This code is shared for viewing only; you may not copy, reuse, or submit it, in whole or in part. See [LICENSE](LICENSE).
