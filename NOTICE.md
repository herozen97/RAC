# Third-party notices

The [MIT license](LICENSE) applies to RAC's original code. The portions adapted
from other projects are identified below. These projects are not installation
requirements.

## Backbone branch

- [`rac/backbone/branch.py`](rac/backbone/branch.py) adapts the embedding,
  sensor-wise encoders, reconstruction block, and prediction heads from the
  implementation accompanying [Ma et al. (2025)](https://proceedings.mlr.press/v267/ma25s.html),
  revision `2b1c98cc092cb26c8ee801c30ca726c904eb44ef`, under MIT.
- The calendar embeddings and sensor-wise forecast code include portions from
  [STID's `stid/arch/`](https://github.com/GestaltCogTeam/STID/tree/e8b313bc591bdd0101a1619962c9b503e75127c0/stid/arch)
  (Shao et al.), under [Apache-2.0](LICENSE-APACHE).
- The moving-average and decomposition helpers include code from
  [Autoformer's `layers/Autoformer_EncDec.py`](https://github.com/thuml/Autoformer/blob/51c7d416ae120b805fd5beef2f4ccf7de496a6ff/layers/Autoformer_EncDec.py),
  under MIT.

### Jiaming Ma (MIT)

```text
MIT License

Copyright (c) 2025 Jiaming Ma

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### Autoformer (MIT)

```text
MIT License

Copyright (c) 2021 THUML @ Tsinghua University

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
