# Official rules: the canon

The engine implements the **official Repos Production rules, Second Edition
(2020), English**. Babel is the only module that never got a Second Edition,
so it uses its First Edition rules (2014). These PDFs are the rules source. If
anything else disagrees with them, including the rest of `docs/rules/`, the
spec or the C++ reference, the PDFs win.

```sh
uv run docs/rules/official/fetch.py   # download → verify sha256 → extract .txt
```

The PDFs are copyrighted, so they are gitignored. Only `manifest.json`
(URLs and hashes) is committed. Running the script puts each `<name>.pdf` and
`<name>.txt` in `pdf/`.

| Module | Edition | Rules | Card effects | Source |
|---|---|---|---|---|
| Base game (3–7 players) | 2nd, 2020 | `base-rules` | `base-effects`, `base-chains` (card list with chains and player counts) | publisher CDN |
| Leaders | 2nd, 2020 | `leaders-rules` | `leaders-effects` | publisher CDN |
| Cities | 2nd, 2020 | `cities-rules` | `cities-effects` | publisher CDN |
| Armada (includes Siracusa) | 2nd, 2020 | `armada-rules` | `armada-effects` | publisher CDN |
| Edifice | 2nd, 2023 | `edifice-rules` | `edifice-effects` | publisher CDN |
| Babel (Tower + Great Projects) | **1st, 2014** | `babel-rules` | (in rulebook) | mirror |
| Promo cards: Architects, Engineers, Mourners, Players and Shadow guilds; Cédrick & Thomas leader; Manneken Pis wonder | 2nd, 2020–22 | `promo-*` | (on sheet) | mirror |

- **Publisher CDN** means `cdn.svc.asmodee.net/production-rprod/...`, Repos
  Production's own downloads. **Mirror** means `play.7wonders-online.com`. Its
  copies of the base and Armada rulebooks are byte-identical to the CDN
  files, and every mirrored sheet carries Repos Production's copyright and
  original InDesign file name.
- Text extraction can't capture the icons. The effects sheets describe each
  icon in words, but which card shows which icon (and `base-chains`, which is
  mostly a picture of the cards) has to be checked by looking at the PDF.

## Edition notes for implementers

- The Second Edition base game has **no 2-player rules**. That variant is
  First Edition only.
- Second Edition changed Age cards and Wonder boards compared with
  First Edition. First Edition sources such as `docs/rules/ubg-*.md`,
  `fandom-*.md` and `references/7wonders-cpp/` are useful for structure only,
  not for card or Wonder data.
- Babel was designed for First Edition. Combining it with Second Edition
  content is not official. The spec keeps it behind an explicit
  First Edition flag (spec §9).
