# Contributing to KBertViTs

Thank you for your interest in contributing to **KBertViTs**!

Because `KBertViTs` is maintained as a **clean, commercial-safe** open-source
TTS engine (licensed under **MPL-2.0**) and also serves as an underlying voice
engine for commercial products by **KodaX-AI** (including KBot), all
contributions must strictly comply with the license, provenance, and CLA rules
below.

---

## 1. Contributor License Agreement (CLA)

To allow **Wei Zhang (张伟) / KodaX-AI** to maintain `KBertViTs` under MPL-2.0
while also retaining the ability to ship commercial/proprietary integrations
and dual-licensed distributions without license conflict:

By submitting a Pull Request, patch, or other contribution ("Contribution") to
this repository, you agree that:

1. **Originality & Authority**: Your Contribution is your original work (or you
   have full legal right to submit it), and does not contain any code copied
   from `GPL`, `AGPL`, `SSPL`, or proprietary/unlicensed repositories (in
   particular, **no code copied from `fishaudio/Bert-VITS2` (AGPL-3.0)**).
2. **Outgoing License**: Your Contribution may be distributed under the
   project's **MPL-2.0** license.
3. **Commercial & Dual-Licensing Grant to Maintainer**: You grant **Wei Zhang
   (张伟) / KodaX-AI** a perpetual, worldwide, non-exclusive, no-charge,
   royalty-free, irrevocable copyright and patent license to reproduce, prepare
   derivative works of, publicly display, publicly perform, sublicense, and
   distribute your Contribution and such derivative works under **MPL-2.0** as
   well as under separate commercial or proprietary license terms.
4. **No Audio/Weight Contamination**: You will not submit copyrighted audio
   clips, unauthorized voice clones, or non-commercial (`NC`) model weights or
   datasets.

> Before merging external PRs, maintainers may require an explicit PR comment
> confirming:
> `I have read and agree to the KBertViTs Contributor License Agreement in CONTRIBUTING.md.`

---

## 2. File-Level License Header Standard

Every new source file authored for `KBertViTs` must include the standard
MPL-2.0 header (Exhibit A):

```python
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Wei Zhang (张伟) / KodaX-AI
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
```

If a file adapts code from an approved MIT upstream (e.g., `BertVITS2pp` or
`stable-audio-tools`), preserve the upstream copyright attribution right below
the header and keep `THIRD_PARTY_NOTICES.md` updated.

---

## 3. Clean-Room & Dependency Rules

Before opening a PR, verify:

- [ ] No code was copied from `AGPL`/`GPL` projects (including `Bert-VITS2`).
- [ ] Every new dependency is listed in `THIRD_PARTY_NOTICES.md` with a
      permissive license (`MIT`, `Apache-2.0`, `BSD-*`, `ISC`, `MPL-2.0`).
- [ ] Desktop runtime code (`runtime/`) has **zero** PyTorch, Python, or
      FFmpeg dependencies.
- [ ] No checkpoints, datasets, or audio samples are committed to Git.
