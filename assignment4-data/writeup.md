# CS336 Assignment 4 (Data): Filtering Language Modeling Data — Writeup

**Environment & Local Execution Note.** All filtering, classifier training, deduplication, tokenization, and language model training were executed locally without Modal on a single node equipped with **2× NVIDIA A100-SXM4-40GB GPUs**, **24 CPU threads**, and **167 GiB RAM**. Core offline assets were downloaded to `local-shared-data/` via [scripts/download_local_assets.py](scripts/download_local_assets.py) (from the same URLs as [scripts/download_data.py](scripts/download_data.py)), and all 21 provided unit tests in `tests/` pass (`uv run pytest -v ./tests`: **21 passed in 1.91s**).

---

## 2 Filtering Common Crawl

### Problem (`look_at_cc`): Looking at Common Crawl (4 points)

#### (a) First web page in `example.warc.gz`
The first HTTP response record in `example.warc.gz` (`CC-MAIN-2026-12`, crawled `2026-03-05T08:39:38Z`) has URL `http://020bld.cn.vauofnj.cn/html/991f998999.html`. It is **no longer accessible**: checking it via `curl -I --max-time 5` returns `curl: (6) Could not resolve host: 020bld.cn.vauofnj.cn` (HTTP `000`), which is typical of ephemeral SEO-spam subdomain farms. From the raw HTML (`<title>百合花花蕊染色洗得掉吗</title>` and template asset paths under `/template/company/qiye005/`), the page is a Chinese SEO-spam article on washing out lily stamen stains embedded inside a generic corporate template for an automotive/rubber repair shop ("昭通市某某橡塑制品维修站").

#### (b) Corresponding record in `example.warc.wet.gz`
The WET extractor kept substantial page chrome that should have been filtered out: UTF-8 BOMs (`\ufeff`), top and sidebar navigation menus ("网站首页", "汽车音响", "汽车电瓶"), repeated dummy contact metadata (`020-123456789`, `地址：联系地址联系地址联系地址`, `邮箱：admin@aa.com}`), breadcrumb trails, unrelated previous/next links ("买桔子的梗是什么意思", "手办怎么清洗"), and the ICP footer. Training a language model on text like this causes it to waste capacity memorizing website navigation templates, emit placeholder contact strings, and internalize degraded grammar — in particular, the scraped Q&A paragraphs suffer from automated character-level keyword stuffing that injects characters of `"百合花花蕊染色洗得掉"` mid-sentence (e.g., `掉落的百合地方`, `染色的花花位置`, `花的蕊染花蜜`, `花的色洗花蜜`, `的得掉花蜜`). Conversely, the page does contain some potentially useful world knowledge: practical household stain-removal steps (vacuuming loose pollen dry before wetting, using makeup remover, hydrogen peroxide, toothpaste, vinegar, or laundry detergent) and a short encyclopedic paragraph describing the taxonomy, morphology, and habitat of lilies (*Lilium*).

#### (c) Contextual usefulness of this example
This example could be useful when training a **web-spam / SEO-injection detector** or (after denoising) a **Chinese everyday household Q&A corpus** covering stain-removal tips. However, it would be harmful in a **high-fluency Chinese assistant or high-stakes factual/reference pretraining set**, because the injected keyword-stuffing tokens corrupt syntax and the fake corporate contact boilerplate lowers reliability.

#### (d) Annotations of 25 additional WET records

Below are the next 25 conversion records (`#1`–`#25`, following `#0` above) from `local-shared-data/CC/example.warc.wet.gz`:

| # | Domain | Language | Page Type | Brief Notes |
|---:|---|---|---|---|
| 1 | `021sakura.com` | Chinese (`zh`) | Corporate news/CMS listing | MetInfo enterprise site template ("风暴平台"); heavy nav menus, mismatched title vs. excerpt body. |
| 2 | `044mm.com` | Chinese / Japanese (`zh`/`ja`) | Adult video aggregator | Explicit NSFW video title/categories, ad-blocker notice, 18+ legal disclaimer. |
| 3 | `0553njl.com` | Chinese (`zh`) | Corporate award index | Hebei No. 4 Construction Engineering Co.; almost entirely duplicated navigation menus and repeated SEO keywords in footer. |
| 4 | `0553njl.com` | Chinese (`zh`) | Corporate press release | Same company; heavy nav header (~600 chars), followed by coherent, grammatically clean news prose about a Yuxian cultural project award letter. |
| 5 | `07921.cn` | Chinese (`zh`) | Regional job board listing | Contains unrendered Vue/template expressions (`{{loginUsername}}`, `{{wageSelectedText ? ...}}`) and browser upgrade banner. |
| 6 | `07921.cn` | Chinese (`zh`) | Regional job board listing | Parameterized pagination URL (`?page=5`) of the same site; nearly identical header/UI chrome to #5. |
| 7 | `100.ubc.ca` | English (`en`) | University alumni profile | University of British Columbia centennial page ("Alanna Tomblin Smith"); legitimate institutional site with coherent English text beneath a large alumni nav menu. |
| 8 | `11235813.org` | Russian (`ru`) | Forum help/search page | IP.Board help directory UI; purely navigational labels and search prompts, minimal prose. |
| 9 | `123-market.ru` | Russian (`ru`) | Portal / brand catalog | Opens with an AdBlock-disable notice followed by category link lists with item counts. |
| 10 | `128437.homepagemodules.de` | German (`de`) | Empty forum user profile | German board profile for `popoji3666` with 0 posts and an outbound promotional homepage URL. |
| 11 | `168ps.com` | Chinese (`zh`) | Pirate streaming listing | Unofficial streaming entry for 1990s Taiwanese variety show *Dragon and Tiger Brothers*; filled with private-use icon glyphs (`\ue625`). |
| 12 | `198gg.com` | Chinese (`zh`) | Adult video aggregator | Explicit NSFW spam categories and clickbait titles. |
| 13 | `1pekesat-exae.mysch.gr` | Greek (`el`) | Educational forum index | Greek distance-education phpBB helpdesk index; mostly UI labels and post counts (`4 Θέματα`). |
| 14 | `2019.whitehorseartshow.com.au` | English (`en`) | Art exhibition item page | Mostly duplicated navigation bar and event date announcements; very thin artwork description. |
| 15 | `223hei.com` | Chinese (`zh`) | Adult video / erotica page | Explicit NSFW categories and graphic description. |
| 16 | `250a.com` | Chinese (`zh`) | Paywalled course download | Dating/PUA course listing with Baidu Pan link/password, membership pricing, and `.mp3` file list. |
| 17 | `26888hd3.com` | Chinese (`zh`) | Online gambling promo | Casino/card-game deposit bonus table (`10元+18` ... `1万元+888`) and wagering terms. |
| 18 | `2e-vaucresson-garches.agse.fr` | French / English / Finnish | Compromised WP blog (spam) | Hijacked French scout website injected with gibberish English/Finnish mail-order-bride SEO spam (`paras maine postimyynti morsian`). |
| 19 | `3344eh.com` | English / Unknown | JS SPA stub | Entire extracted text is 8 bytes: `"Loading\n"`. |
| 20 | `377410.com` | Japanese (`ja`) | Tutoring testimonial index | List of anonymized reviewer links plus mojibake/question-mark placeholders (`体験談?`). |
| 21 | `37online.com` | Chinese (`zh`) | Generic clickbait article | Template/AI-generated sports filler ("激情球场", unnamed teams/leagues) on an entertainment gossip site. |
| 22 | `3iio8u.xyyanglao.com` | Chinese (`zh`) | Hijacked corporate profile | Semiconductor JV (iAPE) profile with online gambling brand `"PA视讯"` injected into headings. |
| 23 | `4008881886.cn` | Chinese (`zh`) | Auto-generated company stub | Shell business directory page combining an incoherent list of business scopes with generic policy slogans. |
| 24 | `431dd.com` | Chinese (`zh`) | Adult video aggregator | Explicit NSFW video grid with ad-block notice and 18+ warning. |
| 25 | `432149.com` | Chinese (`zh`) | Hijacked web-novel mirror | Gambling spam title (`【管.家.婆】`) wrapping a scraped fantasy web-novel chapter (coherent fiction prose inside). |

**How many examples until a "high-quality" webpage?** It takes **4 examples** (`#4`, `0553njl.com/.../3881.html`) to see the first document with genuine, coherent prose (a Chinese corporate news report, though heavily preceded by navigation chrome), and **7 examples** (`#7`, `100.ubc.ca/ubc-centenary/alanna-tomblin-smith/`) to reach the first legitimate English institutional page (also wrapped in navigation menus). Under a stricter criterion requiring *clean, boilerplate-free, informative editorial prose*, **0 of the 25** raw records qualify without further cleaning — illustrating how dominated unfiltered Common Crawl is by SEO spam, adult/gambling aggregators, hijacked domains, and navigation chrome.

---

### Problem (`extract_text`): HTML to text conversion (3 points)

#### (a) Implementation
Implemented `extract_text_from_html_bytes(html_bytes: bytes) -> str | None` in [cs336_data/extract.py](cs336_data/extract.py) (wired to `run_extract_text_from_html_bytes` in [tests/adapters.py](tests/adapters.py)). It attempts strict UTF-8 decoding first, falls back to `resiliparse.parse.encoding.detect_encoding(html_bytes)` (with `latin-1` fallback on `LookupError` and `errors="replace"`), and calls `resiliparse.extract.html2text.extract_plain_text`. Passes `uv run pytest -k test_extract_text_from_html_bytes`.

#### (b) Comparison of Resiliparse extraction vs. WET files
Comparing the first 5 matched URLs between `example.warc.gz` (via Resiliparse) and `example.warc.wet.gz` (`020bld.cn.vauofnj.cn`, `021sakura.com`, `044mm.com`, and two `0553njl.com` pages), both extract almost the exact same visible text — and **neither removes navigation menus, footers, or boilerplate chrome**. However, Resiliparse preserves hierarchical list bullets (`  • ...`), indentation, blank-line paragraph breaks, and certain image alt/logo text (e.g., `昭通市某某橡塑制品维修站`, `Logo关键词`, and escaped `<strong>` tags in attributes), making outputs slightly longer (`1,694` vs. `1,599` chars on `#0`; `1,512` vs. `1,066` on `#1`; `1,830` vs. `1,465` on `#4`), whereas WET prepends the HTML `<title>` and collapses lists and paragraphs into dense single-newline-separated lines. Overall, **Resiliparse is slightly better** for preserving document paragraph and list structure for language modeling and line-level heuristics, though WET avoids emitting spurious `•` tokens (which can affect alphabetic-token ratio filters) and duplicated alt text.

---

### Problem (`language_identification`): Language identification (6 points)

#### (a) Implementation
Implemented `identify_language(text: str) -> tuple[str, float]` in [cs336_data/langid.py](cs336_data/langid.py) (wired to `run_identify_language`), using a cached `fasttext` `lid.176.bin` model, normalizing `\n`/`\r` to spaces before prediction, stripping `__label__`, remapping Chinese variants (`zh-cn`/`zh-tw`/`cmn` → `zh`), and clamping scores to `[0.0, 1.0]`. Passes both tests in `uv run pytest -k test_identify_language`. Also wired `is_english` (`lang == "en" and score >= 0.7`) in [cs336_data/wet_files.py](cs336_data/wet_files.py).

#### (b) Downstream issues and mitigations
Errors in language identification create two failure modes downstream: **false positives** let non-target languages, mojibake, or gibberish leak into a monolingual pretraining set (causing code-switching glitches or wasted capacity), while **false negatives** disproportionately discard minority dialects, non-standard vernaculars (e.g., AAVE, creoles), multilingual/code-switched text, and technical pages heavy in code, math, or proper nouns — silently degrading model competence and fairness for those users. In a high-stakes user-facing deployment, one can mitigate these issues by auditing classifier recall across stratified dialect/domain slices, applying paragraph- or sentence-level (rather than strictly document-level) LID for mixed-language pages, ensembling multiple LID models or calibrating confidence thresholds per domain, exempting verified code/math repositories from natural-language thresholds, and evaluating downstream outputs on disaggregated dialect benchmarks.

#### (c) Evaluation on 20 random WARC examples
Across `2,000` HTML records extracted from `example.warc.gz`, `lid.176.bin` predicted English (`en`) on **608 / 2,000 (30.4%)** at any confidence and **352 / 2,000 (17.6%)** at confidence **`>= 0.70`**. On a random sample of 20 extracted documents (`seed=336`), **5 / 20 (25.0%)** were predicted `en` (`4 / 20 = 20.0%` at `>= 0.70`), **7 / 20** `zh`, **2 / 20** `de`, **2 / 20** `es`, **1 / 20** `vi`, **1 / 20** `cs`, **1 / 20** `fr`, and **1 / 20** `ja`. Manually labeling all 20 shows **18 / 20 exact agreements** and **2 borderline/error cases**: (1) `http://ftp.artfiles.org/gnu.org/libunistring/` is a language-neutral Apache FTP directory listing of `.tar.gz` filenames and timestamps predicted `en` with very low confidence (`0.2052`), and (2) `http://www.hermes.unal.edu.co/...` is a *bilingual* page (Spanish university UI metadata wrapping an English oncology abstract) predicted `en` (`0.7884`); additionally, `svet-hokeje.cz` is genuine Czech mixed with English NHL product names, correctly labeled `cs` at lower confidence (`0.4688`). Based on these observations, a confidence threshold of **`0.70`** is well-suited for English filtering: it cleanly rejects the non-prose directory index (`0.2052`) while retaining all genuine English documents (`0.7884`–`0.9121`).

<details>
<summary>Full table of the 20 random language identification examples</summary>

| # | URL (truncated) | Pred | Score | Manual Label | Match? |
|---:|---|---|---:|---|---|
| 1 | `http://198gg.com/vodtypehtml/50/` | `zh` | 0.8872 | `zh` (adult spam + leading mojibake) | Yes |
| 2 | `http://www.xn--lebensfreudelvenich-26b.de/` | `de` | 0.9921 | `de` | Yes |
| 3 | `http://www.txjj888.cn/about-10923.html` | `zh` | 0.9483 | `zh` (SEO-injected corporate site) | Yes |
| 4 | `http://www.hermes.unal.edu.co/...idProyecto=57872` | `en` | 0.7884 | `es`/`en` bilingual (Spanish UI + EN abstract) | Partial |
| 5 | `https://actibva.com/creditos-rapidos/vivus` | `es` | 0.9831 | `es` | Yes |
| 6 | `http://jiancaiba.com/Support/FAQ/` | `zh` | 0.9969 | `zh` | Yes |
| 7 | `http://ftp.artfiles.org/gnu.org/libunistring/` | `en` | 0.2052 | Non-prose FTP directory index | Error |
| 8 | `http://www.hsyinian.com/ycbk/136.html` | `zh` | 0.9948 | `zh` | Yes |
| 9 | `http://the-butcher.com/albertcuyp/` | `en` | 0.8432 | `en` | Yes |
| 10 | `https://20qb.com/books/470079592/` | `zh` | 0.9917 | `zh` | Yes |
| 11 | `http://www.top10-onlinecasinos.co.uk/microgaming-...` | `en` | 0.9121 | `en` | Yes |
| 12 | `https://66ok.org/tin-tuc/thien-duong-giai-tri-...` | `vi` | 0.9999 | `vi` | Yes |
| 13 | `http://images.google.fr/url?q=...` | `en` | 0.8344 | `en` (redirect notice) | Yes |
| 14 | `https://7dies.net/la-estrategia-del-boomerang-...` | `es` | 0.9761 | `es` | Yes |
| 15 | `http://www.ccu-1.cn/zendainc_Article_11748702.html` | `zh` | 0.9350 | `zh` (with inline pinyin) | Yes |
| 16 | `http://www.svet-hokeje.cz/hokejove-ud-minidresy/...` | `cs` | 0.4688 | `cs` (with NHL/English terms) | Yes |
| 17 | `http://aideadomicilecoaticook.com/aide-financiere/` | `fr` | 0.9907 | `fr` | Yes |
| 18 | `http://www.elektro-toepfer.de/elektroheizungen.html` | `de` | 0.9940 | `de` | Yes |
| 19 | `http://www.hfhbyp.com/product_7520.html` | `zh` | 0.9889 | `zh` | Yes |
| 20 | `http://sendai-motors.com/works/...` | `ja` | 0.9992 | `ja` | Yes |

</details>

---

### Problem (`mask_pii`): Personally identifiable information (3 points)

#### (a)–(c) Implementation
Implemented `mask_emails`, `mask_phone_numbers`, and `mask_ips` in [cs336_data/pii.py](cs336_data/pii.py) (wired to `run_mask_emails`, `run_mask_phone_numbers`, and `run_mask_ips`), replacing matches with `|||EMAIL_ADDRESS|||`, `|||PHONE_NUMBER|||`, and `|||IP_ADDRESS|||` respectively and returning `(masked_text, count)`. The IPv4 regex enforces valid octets `0–255` without leading zeros and preserves trailing sentence punctuation; all 5 unit tests in `tests/test_pii.py` pass.

#### (d) Downstream problems and mitigations
Naïvely applying regex PII masking across a pretraining corpus corrupts benign numeric and technical text — replacing software version numbers, decimal fractions, catalog/part IDs, database keys, and documentation/private IP addresses (e.g., `127.0.0.1`, `192.168.1.1`) — which degrades math, code, and networking capabilities. It can also cause the trained model to hallucinate literal placeholder tokens (`|||EMAIL_ADDRESS|||`) during normal generation. To mitigate these issues, one can combine regexes with context-aware NER classifiers (requiring surrounding cues like `Tel:` or `Contact`), allowlist non-routable/documentation IP ranges (RFC 1918 / RFC 5737), exclude numeric sequences immediately preceded by decimal separators or version prefixes, mask the cross-entropy loss on placeholder tokens (or substitute synthetic realistic fake values instead of sentinel strings), and pair masking with post-training privacy guardrails.

#### (e) Inspection of 20 random masked WARC examples
Out of `2,000` extracted WARC records, **765 (38.3%)** had at least one PII match. Inspecting 20 random modified documents revealed clean email masking (e.g., `socrate.djiloyoubessi@unil.ch`, `sbs8news@sbs.co.kr`, `dscon86@yeah.net`), alongside clear **false positives** and **false negatives** for phone numbers:
- **False positives:** European comma-decimal fractions on `gabrielamoya.com` (`0,0602670464` → `0,|||PHONE_NUMBER|||`, triggering 56 spurious replacements on one page), Chinese ICP government filing numbers (`沪ICP备2024102094号` → `沪ICP备|||PHONE_NUMBER|||号` on `1314inn.com`), 10-digit Bosch diesel nozzle part numbers (`0433172485`, `0433172521` on `gulatiautotraders.com`), and product/filing IDs (`2023001904` on `ntkfjj.com`).
- **False negatives:** Non-US phone formats missed by our US-centric 10-digit regex, including Chinese landlines and 400 hotlines (`021-67896629`, `0431-84680173`, `0631-5759439`, `400-6787-447`), Korean numbers (`02-2113-6000`, `01068103129`, `0504-147-3129`), Thai numbers (`(+66)38-488490`, `(+66)81-3512890`), and Vietnamese numbers (`(84) 8 62743458`, `0286274 3458`, `0903 064 855`, `0979.106.855`).

---

### Problem (`harmful_content`): Harmful content (6 points)

#### (a)–(b) Implementation
Implemented `classify_nsfw` and `classify_toxic_speech` in [cs336_data/toxicity.py](cs336_data/toxicity.py) (wired to `run_classify_nsfw` and `run_classify_toxic_speech`) using the Dolma Jigsaw fastText bigram models (`dolma_fasttext_nsfw_jigsaw_model.bin` and `dolma_fasttext_hatespeech_jigsaw_model.bin`). Both `test_classify_nsfw` and `test_classify_toxic_speech` pass.

#### (c) Downstream problems and mitigations
Applying Jigsaw-trained toxicity and NSFW filters blindly can systematically erase benign, valuable data — including medical/sexual-health education, legal and historical discussions of hate speech or extremism, literature containing profanity, and innocuous discussions of marginalized identities or LGBTQ+ topics (a well-documented bias of Wikipedia comment classifiers that over-index on identity terms and AAVE). Over-filtering can also leave a model less calibrated when asked to analyze, moderate, or refuse toxic user inputs. Mitigations include running English-trained classifiers *only* on English-filtered text, choosing high-precision confidence thresholds (e.g., `>= 0.85`), exempting curated educational/medical domains, auditing false-positive rates across demographic subgroups, and balancing light pretraining filtering with post-training safety alignment.

#### (d) Evaluation on 20 random WARC examples
Across `2,000` raw WARC documents, the classifiers flagged **13 (0.65%)** as `nsfw` and **27 (1.35%)** as `toxic` (**27 / 1.35%** flagged by either). In the 20 randomly sampled documents, **0 / 20** were flagged by the models, yet manual inspection identified **2 / 20 (10%)** clearly explicit adult/NSFW Chinese spam pages that both models scored `non-nsfw` / `non-toxic` with confidence **`1.0000`** (`http://www.emuzhi.cn/visual_detail.asp?id=953`, stuffed with explicit AV porn keywords, and `http://www.jp502.com/html/qglx/lx/2013/0309/1120.html`, sexually explicit clickbait), plus 1 Indonesian gambling spam page (`launchcrew.co`, lower `non-toxic` confidence `0.6002`). Separately inspecting the 27 flagged records among the 2,000 docs also revealed non-English **false positives** (`internet-warenwirtschaft-blog.de`, a benign German inventory-software blog flagged `toxic` at `0.919`, and `russiafoto.ru` at `0.761`), whereas genuine English porn spam (`asyretaneedijy.atspace.org`, `pornravage.com`, `studiobangchau.com`) scored **`0.986–1.000`** (`bangkokporn.org`: `0.806` NSFW / `0.896` toxic; `gabrielamoya.com`: `0.941` toxic). This highlights that English-trained Jigsaw models have near-zero recall on non-English adult spam; applied *after* English LID, a threshold of **`0.85`** for both `nsfw` and `toxic` provides high precision without discarding benign borderline text.

---

### Problem (`gopher_quality_filters`): Gopher quality filters (3 points)

#### (a) Implementation
Implemented `gopher_quality_filter(text: str) -> bool` in [cs336_data/quality.py](cs336_data/quality.py) (wired to `run_gopher_quality_filter`), enforcing all four required rules: `50 <= num_words <= 100,000`, `3.0 <= mean_word_len <= 10.0`, `ellipsis_line_ratio <= 0.30`, and `alphabetic_word_ratio >= 0.80`. All 7 tests in `tests/test_quality.py -k test_gopher` pass.

#### (b) Evaluation on 20 random WARC examples
Across `2,000` raw extracted WARC documents, **849 / 2,000 (42.5%)** passed; in our 20 random examples, **9 / 20 (45%)** passed and **11 / 20 (55%)** were rejected. Comparing against manual judgment exposed two systematic failure modes:
- **False negatives (good pages rejected):** Because Resiliparse renders HTML `<li>` items with standalone bullet tokens (`•`), pages with many menu/list items drop slightly below the `0.80` alphabetic-word ratio despite rich body text — e.g., `actualidadfilatelica.blogspot.com` (a 4,677-word Spanish philately article, `alpha_ratio=0.685`), `flur-tec.de` (a 1,485-word German crane-license guide, `alpha_ratio=0.789`), and `aircraftregister.net` (3,160 words, `alpha_ratio=0.773`).
- **False positives (low-quality pages kept):** Syntactically well-formed SEO spam and boilerplate-heavy corporate pages pass all four heuristics effortlessly — e.g., `launchcrew.co` (1,218-word Indonesian online gambling SEO spam, `alpha_ratio=0.983`), `abbcfp.com/austintexas/` (231-word nav-dominated fire-protection service list, `alpha_ratio=0.827`), and `lifapack.com/news/2.html` (640-word B2B catalog page, `alpha_ratio=0.845`).

---

### Problem (`quality_classifier`): Quality classifier (15 points)

#### (a)–(b) Data collection, training, and validation
Implemented in [scripts/train_quality_classifier.py](scripts/train_quality_classifier.py) and loaded by `classify_quality` / `quality_score_wiki` in [cs336_data/quality.py](cs336_data/quality.py) (wired to `run_classify_quality`):

1. **Positive examples (`__label__wiki`, 2,500 docs):** Stream-decompressed `enwiki-20260501-pages-articles-multistream1.xml-p1p41242.bz2` in memory to extract `160,001` raw `<ref>` external URLs, filtered out binary/media extensions and slow archive/social domains, capped at `<= 6` URLs per domain to select **`8,000` diverse URLs across `5,548` domains**, and concurrently scraped `7,607` URLs (`3,689` HTML responses fetched). Applying English LID (`>= 0.70`), `gopher_quality_filter`, soft-404/JS-wall checks, and NSFW/toxic filtering (`< 0.80`) yielded **`2,500` clean positive documents**.
2. **Negative examples (`__label__cc`, 2,500 docs):** Extracted `2,500` documents (`>= 10` words) from `example.warc.gz` — `1,875` (75%) English (`>= 0.50`) so the classifier learns *quality* rather than merely English language ID, plus `625` (25%) non-English/other CC pages.
3. **Training & Quantization:** Split 90/10 into `4,500` train / `500` held-out validation documents (`seed=42`) and trained a supervised `fastText` bigram classifier (`lr=0.5`, `epoch=15`, `wordNgrams=2`, `dim=64`, `bucket=200_000`, `minCount=2`, `loss="softmax"`). We then quantized the model (`qnorm=True, retrain=True, cutoff=100_000`) from `105.70 MB` (`.bin`) down to **`4.46 MB`** at [cs336_data/models/quality_classifier.ftz](cs336_data/models/quality_classifier.ftz).

| Model Variant | Size | Val Accuracy | Precision | Recall | F1 | `low_quality_cc.txt` | `high_quality_wiki_reference.txt` |
|---|---:|---:|---:|---:|---:|---|---|
| Full `.bin` | 105.70 MB | **92.40%** | 0.9291 | 0.9291 | 0.9291 | — | — |
| Quantized `.ftz` (active) | **4.46 MB** | **91.80%** | 0.9127 | 0.9366 | 0.9245 | `cc` (**1.0000**) | `wiki` (**0.9978**) |

Passes `uv run pytest -k test_classify_quality`.

---

## 3 Deduplication

### Problem (`exact_deduplication`): Exact line deduplication (3 points)
Implemented `exact_line_deduplication(input_files, output_directory)` in [cs336_data/deduplication.py](cs336_data/deduplication.py) (wired to `run_exact_line_deduplication`). Pass 1 counts occurrences of each line keyed by a fixed-size 128-bit `hashlib.blake2b(digest_size=16)` digest of `line.rstrip("\r\n")`; Pass 2 rewrites each file to `output_directory / src.name` retaining original line endings only for lines with count `== 1`. Passes `uv run pytest -k test_exact_line_deduplication`.

### Problem (`minhash_deduplication`): MinHash + LSH document deduplication (8 points)
Implemented `minhash_deduplication(input_files, num_hashes, num_bands, ngrams, jaccard_threshold, output_directory)` in [cs336_data/deduplication.py](cs336_data/deduplication.py) (wired to `run_minhash_deduplication`). Each document is normalized following RefinedWeb (NFD Unicode normalization, stripping combining accent marks `Mn`, lowercasing, stripping punctuation, collapsing whitespace), converted into normalized word `n`-gram sets, hashed via `mmh3.hash64` into vectorized Dietzfelbinger multiply-shift `uint64` universal hash permutations (`((h * a + b) >> 32).min(axis=0)`), bucketed across `num_bands` LSH bands of `num_hashes // num_bands` rows, verified with exact normalized `n`-gram Jaccard similarity (`>= jaccard_threshold`), clustered transitively via Union-Find, and deduplicated by randomly retaining one original unmodified document per connected component. Passes both `test_minhash_deduplication_exact_duplicates` and `test_minhash_deduplication_fuzzy_duplicates`.

---

## 4 Filter Data for Language Modeling

### Problem (`filter_data`): Filter data for language modeling (6 points)

#### (a) Filtering pipeline and per-stage attrition breakdown
Implemented in [scripts/filter_wet_local.py](scripts/filter_wet_local.py), which streams `40` randomly sampled WET files (`seed=336`) from **`CC-MAIN-2026-17`** (`100,000` total WET files in the crawl) in batches of 8, processes each batch in parallel using `concurrent.futures.ProcessPoolExecutor(max_workers=8)`, deletes raw WET files after each batch to stay within local disk limits, and runs global decontamination and deduplication across all surviving documents.

In addition to our Section 2.7 Wikipedia-reference classifier (`p_wiki`), and as explicitly permitted by the assignment handout (pp. 12 & 14), we trained a second domain-affinity fastText classifier ([scripts/train_paloma_classifier.py](scripts/train_paloma_classifier.py)) using decoded documents from `tokenized_paloma_c4_100_domains_validation.bin` (`14,053` docs `>= 30` words; `5,444` balanced positives vs. `5,444` random English CC WET negatives, achieving **97.98% validation accuracy / 0.9799 F1**). Crucially, **zero validation data is copied into training**, and Stage 8 performs strict **13-word normalized n-gram decontamination** against all **`7,053,514`** unique 13-grams in Paloma C4-100 validation.

The per-stage breakdown across all **`855,149`** raw conversion records (`807,271` total discarded; `216,515` English-filtered with `168,637` English discarded) is shown below:

| Stage | Filter / Transformation | Docs Removed | % of Raw (`855,149`) | % of All Discarded (`807,271`) | % of English Discarded (`168,637`) | Docs Remaining |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Raw `CC-MAIN-2026-17` WET records (40 files) | — | — | — | — | 855,149 |
| 1 | Suspicious URL blocklist (`/login`, `/cart`, `/tag/`, `/author/`, adult/gambling) | 60,752 | 7.10% | 7.53% | — | 794,397 |
| 2 | Pre-LID minimum length (`< 50` words) | 46,311 | 5.42% | 5.74% | — | 748,086 |
| 3 | English language ID (`lid.176.bin`, `lang == "en"` and `score >= 0.70`) | 531,571 | 62.16% | 65.85% | — | **216,515** |
| 4 | Line-level boilerplate cleaning (cookie/JS/nav/pipe lines; drop if `< 50` words left) | 3,206 | 0.37% | 0.40% | 1.90% | 213,309 |
| 5 | Gopher quality filter (`gopher_quality_filter`) | 11,239 | 1.31% | 1.39% | 6.66% | 202,070 |
| 6 | Extra C4/Gopher heuristics (`>= 2` stopwords, `#`/`...` ratio `<= 0.1`, `>= 25%` terminal punct lines, `>= 60%` unique lines) | 90,817 | 10.62% | 11.25% | 53.85% | 111,253 |
| 7a | NSFW filter (`classify_nsfw`, `score >= 0.85`) | 32 | 0.004% | 0.004% | 0.02% | 111,221 |
| 7b | Toxic speech filter (`classify_toxic_speech`, `score >= 0.85`) | 55 | 0.006% | 0.007% | 0.03% | 111,166 |
| 8 | Quality classifier ensemble (`0.35 * p_wiki + 0.65 * p_paloma >= 0.25`) | 61,353 | 7.17% | 7.60% | 36.38% | **49,813** |
| 9 | PII masking (`mask_emails`, `mask_phone_numbers`, `mask_ips` — in-place) | 0 *(11,627 modified)* | — | — | — | 49,813 |
| 10 | Paloma C4-100 13-gram decontamination (`7,053,514` val hashes) | 273 | 0.032% | 0.034% | 0.16% | 49,540 |
| 11 | Global exact line deduplication (`1,252,910 / 3,807,428` lines [32.9%] stripped; drop `< 50` words) | 1,658 | 0.194% | 0.205% | 0.98% | 47,882 |
| 12 | Global MinHash + LSH fuzzy dedup (`128` hashes, `16` bands, 5-grams, Jaccard `>= 0.80`) | 4 | 0.0005% | 0.0005% | 0.002% | **47,878** |

- **PII masking summary (Stage 9):** Modified **`11,627`** documents (`23.3%` of pre-dedup survivors), masking **`13,186`** emails, **`12,558`** phone numbers, and **`1,021`** IPv4 addresses.
- **Final filtered corpus:** **`47,878` documents** (**5.60%** of raw records; **22.11%** of English records), **`60,052,945` words** (`372.2 MB` uncompressed UTF-8 text; `162.83 MB` gzipped JSONL at `local-shared-data/filtered/filtered_corpus.jsonl.gz`).

![Filtering Funnel](figures/filter_funnel.svg)

#### (b) Runtime and extrapolation to 2,500 WETs and full Common Crawl

| Scope | Download Time | Per-File Filter (8 CPU workers) | Global Decontam + Dedup (1 process) | Compute-Only Total |
|---|---:|---:|---:|---:|
| **40 raw WET files (measured)** | 315.8 s (5.3 min, incl. 503 backoff) | **215.8 s** (3.6 min; 41.5 s mean CPU/file) | **406.3 s** (6.8 min) | **622.1 s (10.4 min)** |
| **2,500 raw WET files (extrapolated, 62.5×)** | ~5.5 hrs (or ~0 if local volume) | **~3.7 hrs** *(~14 min on 128 workers)* | **~7.1 hrs** *(lower bound)* | **~10.8 hrs** |
| **Full `CC-MAIN-2026-17` (`100,000` WETs, 2,500×)** | ~9.1 days *(single stream)* | **~149.8 hrs (6.2 days)** *(~9.4 hrs on 128 workers)* | **~282.2 hrs** *(lower bound)* | **~432.0 hrs (~18.0 days)** |

*Note on scaling:* Per-file filtering is embarrassingly parallel (`~41.5 CPU-sec/WET` ≈ `~1,154 CPU-hours` for all `100,000` WET files). Global exact line deduplication and MinHash+LSH require distributed hash-partitioning (e.g., Spark/Ray/MapReduce) at full Common Crawl scale (`~3,456` extrapolated total CPU-hours linearly, plus network shuffle overhead), because in-memory `Counter` and LSH bucket hash tables grow with unique line and document counts.

---

### Problem (`inspect_filtered_data`): Inspect filtered data (4 points)

#### (a) Five random examples from the final filtered dataset

1. **`https://adaptationguide-va.com/room-for-the-river/`** (`2,753` words; `score=0.735`, `p_wiki=0.993`, `p_paloma=0.597`)
   > *"For over 800 years, Dutch flood control techniques revolved around dike building. However, in the wake of the rapidly changing climate and a series of disastrous floods in the 1990s, experts maintained that if nothing changed, the country would be trapped in a perpetual cycle of increasing the strength and height of their dikes..."*
   - **Assessment:** Long-form, well-edited policy/engineering essay explaining Dutch climate-adaptation history. **Highly worthwhile** for language modeling and well aligned with C4-100 informative domains.

2. **`https://eklavyafcb.github.io/`** (`4,489` words; `score=0.684`, `p_wiki=0.949`, `p_paloma=0.542`)
   > *"Machine Learning Postdoctoral Researcher. Currently working at Earth Species Project in the Foundations Model Team. PhD graduate from EPFL... My PhD research focused on self-supervised representation learning for analyzing human and non-human vocal communication..."*
   - **Assessment:** Technical academic researcher homepage containing paper abstracts and biographical prose (with minor concatenated tag strings like `Acoustic TokensDiscretizationVector QuantizationBioacoustics`). **Worthwhile** for scientific/technical vocabulary and reasoning.

3. **`https://benroxholdings.com/2020/03/12/us-attorney-geoffrey-berman-asserts-independence-from-justice-department/`** (`533` words; `score=0.939`, `p_wiki=0.989`, `p_paloma=0.912`)
   > *"(CNN) Geoffrey Berman, the US attorney in Manhattan, asserted his office’s independence from politics on Monday in his first public comments since career prosecutors have clashed with Justice Department leadership over the handling of politically sensitive cases..."*
   - **Assessment:** Clean, grammatical journalistic news article closely matching C4 news domains (reflected in `p_paloma=0.912`). **Very worthwhile** for minimizing Paloma C4-100 perplexity.

4. **`https://www.thornley.info/pipa.html`** (`387` words; `score=0.657`, `p_wiki=0.264`, `p_paloma=0.868`)
   > *"Pipa Biometric Security System. Sher Khan, an entrepreneur, patented a unique biometric security system that uses fingerprints in a sequence (like a PIN) to provide enhanced authentication for banking and high-security applications. I was engaged to lead the project..."*
   - **Assessment:** Coherent first-person software engineering case study describing requirements, database design, and authentication workflows. **Worthwhile** for technical/explanatory English prose.

5. **`https://www.inmemoriamservices.com/obituary/Cheryl-Pacello/1073225/memorial-tree?...`** (`58` words; `score=0.308`, `p_wiki=0.700`, `p_paloma=0.097`)
   > *"In loving memory Cheryl Lynn Pacello 1949 - 2025. Show your support for Cheryl Lynn Pacello by purchasing flowers and gifts. Show the family you care by planting a single tree for Cheryl in the area of greatest need..."*
   - **Assessment:** Short, templated sympathy/flower-purchase page that barely cleared `min_words=50` and `score=0.25` via `p_wiki=0.700` despite a very low `p_paloma=0.097`. **Not worthwhile** — motivates raising the minimum length threshold and enforcing a `p_paloma` floor in future iterations.

#### (b) Five random discarded or modified examples from the original WETs

1. **Removed by `non_english (pt, 0.959)` — `https://www.arquivo.presidencia.pt/results?...`**
   > *"Resultados de pesquisa - Arquivo Histórico da Presidência da República - Archeevo... Lista de resultados Serviços disponíveis Guardar resultados..."*
   - **Assessment:** Portuguese archival search-results listing. Removal is **fully justified** (non-English and boilerplate search UI).

2. **Removed by `url_filter` — `https://www.usalacrosse.com/magazine/articles/author/jacob_richman/2022/05`**
   > *"Articles | USA Lacrosse Skip to main content... Shop Donate Section College Men Women High School Boys Girls... Join Login Reset Search..."*
   - **Assessment:** Author archive index page (`/author/`) dominated by navigation links and article teasers. Removal is **justified** because index pages add redundant chrome and snippet fragmentation.

3. **Removed by `extra_heuristics` — `https://www.montclair.edu/student-services/2026/01/16/academic-engagement-verification-requirement/`**
   > *"Academic Engagement Verification Requirement – Student Services - Montclair State University... Red Hawk Pantry Rocky the Red Hawk... Student Services Guide for Faculty and Staff..."*
   - **Assessment:** Genuine university policy page that was rejected because an unusually long navigation header drove the terminal-punctuation line ratio below `0.25`. Removal is **partially over-aggressive (false negative)** — running cross-document exact line dedup *before* the punctuation-ratio heuristic would recover pages like this.

4. **Removed by `quality_classifier (combined=0.002, wiki=0.000, paloma=0.003)` — `https://www.nyxtbig.com/how-to-track-who-likes-your-youtube-account/`**
   > *"How to Track Who Likes Your YouTube Account? - NyxtBig Facebook Instagram Skype X Youtube... Are you a YouTube creator looking to gain insights into your audience’s engagement?..."*
   - **Assessment:** Generic clickbait SEO filler blog post wrapped in social-share headers. Removal is **justified** for a high-quality C4-100 corpus.

5. **Removed by `minhash_lsh_fuzzy_duplicate` — `https://www.flowtekpipes.com/patna/swr-pipes-fittings.html`** (and **modified by `pii_masking`** — `http://nasejedlo.sk/high-12-free-video-chat-websites-to-chat-with-strangers-2022/`)
   > *"SWR Pipes & Fittings Manufacturers in Patna... We are a reliable SWR Pipes & Fittings Manufacturers in Patna help make modern drainage..."*
   - **Assessment:** Templated geo-swapped local SEO page near-duplicate of another city page on the same domain; removal by MinHash+LSH is **fully justified**. (Similarly, on `nasejedlo.sk`, PII masking replaced the contact email with `|||EMAIL_ADDRESS|||`, which is justified, while missing the Slovak phone number `0949 001 656`.)

#### (c) Pipeline iterations and observations
1. **Threshold calibration sweep on `example.warc.wet.gz`:** Before launching the 40-WET-file run, we swept the combined classifier threshold `0.35 * p_wiki + 0.65 * p_paloma` across `{0.00, 0.25, 0.35, 0.45, 0.55, 0.65}` on `example.warc.wet.gz` (`19,637` raw records → `4,935` English → `2,424` passing heuristics & harmful filters):
   - `thresh=0.00`: `2,424` docs (`100%`), `2.79M` words (~`148M` raw tokens / 40 WETs)
   - `thresh=0.25`: `873` docs (`36.0%`), `1.31M` words (~`70M` raw tokens / 40 WETs)
   - `thresh=0.35`: `616` docs (`25.4%`), `1.03M` words (~`55M` raw tokens / 40 WETs)
   - `thresh=0.45`: `385` docs (`15.9%`), `0.73M` words (~`39M` raw tokens / 40 WETs)
   - `thresh=0.65`: `143` docs (`5.9%`), `0.35M` words (~`19M` raw tokens / 40 WETs)
   Because fastText's softmax scores are sharply bimodal near `0` and `1`, lowering the default threshold from `0.45` to **`0.25`** prevented severe token starvation (~30M post-dedup tokens, which would repeat `~8.7×` during a `262M`-token run) while still rejecting **64%** of heuristic-passing English documents (`61,353` dropped across 40 WETs) and landing at **`84.7M` unique GPT-2 tokens** (`~3.10` epochs over `262M` sampled tokens).
2. **Adding Paloma C4-100 domain scoring + 13-gram decontamination:** Combining `p_wiki` (`0.35` weight) with `p_paloma` (`0.65` weight) boosted alignment with C4 news/editorial/reference prose, while 13-gram decontamination removed `273` overlapping documents (e.g., SEC EDGAR boilerplate and quote lists) to guarantee zero validation leakage.
3. **Additional opportunities identified during manual inspection:** Inspection of `modified_pii_examples` caught occasional Markov-scrambled SEO ebook spam (`dogeasy.de`, `policeband.org`: *"He is that the Soviets are less own to get regular books than has advised taken..."*) that evades bag-of-words fastText classifiers, as well as short memorial templates (`inmemoriamservices.com`, 58 words). In a future iteration, adding a lightweight **KenLM 5-gram perplexity filter**, raising `min_words` from `50` to `100`, requiring `p_paloma >= 0.15`, and running **exact line dedup before the terminal-punctuation heuristic** (to rescue nav-heavy university pages like `montclair.edu`) would further improve both precision and recall.

---

### Problem (`tokenize_data`): Tokenize data (2 points)
Implemented [scripts/tokenize_local.py](scripts/tokenize_local.py) using the GPT-2 fast tokenizer (`AutoTokenizer.from_pretrained("gpt2", use_fast=True)`), appending `<|endoftext|>` (`eos_token_id = 50256`) after every document across 16 parallel worker processes and serializing directly as contiguous `np.uint16` bytes (`local-shared-data/filtered/filtered_corpus_gpt2.bin`).

- **Total tokens in filtered dataset:** **`84,679,252` `uint16` tokens** (`169.36 MB`, `47,879` EOS tokens across `47,878` documents; token ID range `[0, 50256]`).
- **Tokenization runtime:** **`21.8 s`** (`3.89M tokens/s`).

---

### Problem (`train_model`): Train model (8 points)

#### Setup & Training Procedure
To keep [scripts/train.py](scripts/train.py), [cs336_basics/train_config.py](cs336_basics/train_config.py), and [cs336_basics/model.py](cs336_basics/model.py) completely unmodified, local 2-GPU DDP training was launched via [scripts/train_local.py](scripts/train_local.py), which imports `BasicsTransformerLM`, `get_batch`, `get_cosine_lr`, `ModelConfig`, and `TrainingConfig` directly from `cs336_basics`:

- **Model architecture (unmodified):** `430.13M` total parameters (`327.21M` non-embedding): `vocab_size=50257`, `context_length=512`, `d_model=1024`, `d_ff=3072`, `num_layers=24`, `num_heads=16`, `rope_theta=10000.0`, `bfloat16` mixed precision.
- **Optimizer & schedule (unmodified):** Fused `AdamW` (`lr=6e-4`, `min_lr=6e-5`, `warmup_ratio=0.03` [60 warmup steps], cosine decay, `weight_decay=0.1` on `>= 2D` tensors, `betas=(0.9, 0.98)`, `eps=1e-9`, `max_grad_norm=1.0`).
- **Local hardware adaptation:** On 2× NVIDIA A100-SXM4-40GB GPUs (instead of 8× B200), `micro_batch_size=32` OOMed on step 2 (`37.06 / 39.49 GiB`), and `torch.compile` stalled in TorchInductor across the `einx` RoPE ops inside DDP. Running eager mode (`--no-compile`, using FlashAttention SDPA and fused AdamW) with `micro_batch_size=16` and `grad_accum_steps=5` (`2 × 16 × 5 × 512 = 81,920` tokens/step) trained stably at **`62.1k tokens/s`** across **`2,000` optimization steps** (**`163,840,000` sampled tokens ≈ `1.93` epochs** over our `84,679,252`-token deduplicated corpus) in **`44.4 minutes`** (`2,662.3 s` total including all 11 validation evaluations).
- **Validation protocol:** Evaluated every `200` steps on **`tokenized_paloma_c4_100_domains_validation.bin`** (`9,761,402` tokens) using `eval_iters=150`, `eval_batch_size=32` (`2,457,600` tokens per evaluation, fixed RNG seed `12345` for low-variance comparison across checkpoints).

#### Results & Learning Curve
- **Best Paloma C4-100 validation loss:** **`4.1911`** (**perplexity `66.10`**) at **step `2,000`** (`163.84M` tokens) — down monotonically at every single evaluation checkpoint from `10.8438` (`PPL 51,215.62`) at initialization, with zero signs of overfitting across `1.93` epochs.
- **Final training loss:** `3.5982` (`lr = 6.00e-05`).
- **Saved checkpoint:** `local-shared-data/output/gpt2_430m_local/model_bf16.pt` (`860.3 MB`), metrics in `local-shared-data/output/gpt2_430m_local/train_metrics.json`.

| Step | Cumulative Tokens | Epochs | Train Loss | Paloma C4-100 Val Loss | Paloma C4-100 Val PPL | Wall Time (min) |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.0M | 0.00 | — | 10.8438 | 51,215.62 | 0.4 |
| 200 | 16.4M | 0.19 | 5.9629 | 5.9823 | 396.37 | 4.8 |
| 400 | 32.8M | 0.39 | 5.0781 | 5.2519 | 190.93 | 9.2 |
| 600 | 49.2M | 0.58 | 4.5761 | 4.8326 | 125.54 | 13.5 |
| 800 | 65.5M | 0.77 | 4.2298 | 4.6026 | 99.75 | 17.9 |
| 1,000 | 81.9M | 0.97 | 3.9860 | 4.4571 | 86.24 | 22.3 |
| 1,200 | 98.3M | 1.16 | 3.9277 | 4.3581 | 78.11 | 26.7 |
| 1,400 | 114.7M | 1.35 | 3.7212 | 4.2856 | 72.65 | 31.2 |
| 1,600 | 131.1M | 1.55 | 3.6797 | 4.2391 | 69.34 | 35.6 |
| 1,800 | 147.5M | 1.74 | 3.6202 | 4.2088 | 67.27 | 40.0 |
| **2,000** | **163.8M** | **1.93** | **3.5982** | **4.1911** | **66.10** | **44.4** |

![Training and Validation Learning Curve](figures/learning_curve.svg)

*(Note: For readability, the plot omits the step 0/1 random-initialization spike at `~10.84` so the `3.0–9.0` convergence region is clearly visible.)*

#### Qualitative Generations (`temperature=0.7, top_k=50, max_new_tokens=100`)

1. **Prompt:** `"Linda was on a walk in the park"`
   > `. He said, "I was very happy with that." "I just wanted to say, "I don't mind, but I'm a stranger to this, and I just want to know how I can get here. So I always want to be in the open. "This is a very interesting study of a book, and I got to the conclusion that I really can't really be one of those books. It's not about the book itself. But the book is about the`

2. **Prompt:** `"In recent years, scientists have discovered that"`
   > ` plants from our ancestors were not only one of the 15 most important species, but also the most important species of plants. As winter approaches, plants and animals are closely intertwined, and these changes can have long-term impacts on the environment. This means that plants and animals are deeply rooted in the native flora and fauna of the region. As a result, plants and animals are increasingly interconnected, contributing to the development of new plant organisms and ecosystems. This is a testament to the`

3. **Prompt:** `"The history of modern computing began in"`
   > ` the 1960s, when the organization of the company was founded, in an era of technological advancements and innovative technologies. For more than a century, the Internet has witnessed huge advancements in computing, which will inform and inform future technological advancements. The first of the Linux kernel was developed in the early 2000s, when the computer hardware was invented and the computer system was designed, and it was designed to display the number of common and innovative applications that the company was made in, the number of common and`

Even after only `163.8M` sampled tokens (`1.9%` of the full 8.6B-token 8× B200 budget), the model produces grammatical, clean, boilerplate-free English prose with zero navigation artifacts, zero HTML noise, and zero memorized PII strings. Scaling up from 40 to 2,500 WET files and running the full `16,384` steps (`8.59B` tokens) with the unmodified `scripts/train.py` would push validation loss substantially lower along the same smooth power-law trajectory.
