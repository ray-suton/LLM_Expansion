# Prompt Family Design Review

## Problem Interpretation

We want prompt families that make representation geometry falsifiable:

- correlated pairs should be close for a clear semantic reason;
- random controls should span broad regions instead of accidentally forming a tight cluster;
- every family should have enough points for PCA and distance summaries without making runs expensive.

The current sentence/article families use `64` prompts each. The word-only
controls intentionally use `32` prompts each. The AG News random-control pool
uses a label-balanced sample of `64` real articles; distances are computed from
exact all-pair enumeration. The MIND random-control pool uses one prompt from
each of `64` real news subcategories; distances are computed from exact
category-disjoint all-pair enumeration. The MIND same-category comparator uses
`32` designed pairs, each from one MIND subcategory. The current compact
external suite has `512` prompts after dropping `stsb_mid_similarity` and the
rejected random 43-word-bag control.

## Current External 512 Suite

Use nine families, `512` prompts total.

| Family | Count | Pairing | Source | Purpose |
| --- | ---: | --- | --- | --- |
| `stsb_high_similarity` | 64 | 32 designed sentence pairs | STS-B | Sentence-level semantic-near control. |
| `stsb_low_similarity` | 64 | 32 designed sentence pairs | STS-B | Sentence-level semantic-far control. |
| `ag_news_same_topic` | 64 | 32 designed article pairs | AG News | Topic-level same-class control. |
| `ag_news_cross_topic` | 64 | 32 designed article pairs | AG News | Topic-level cross-class control. |
| `ag_news_random_64_stratified` | 64 | exact 2016 all-pairs at analysis time | AG News | Dataset-native random article cloud; supports all-pair, within-label, and between-label summaries. |
| `mind_news_same_category` | 64 | 32 designed article pairs | MIND | Fine-grained same-subcategory news comparator. |
| `mind_news_random_64_category` | 64 | exact 2016 category-disjoint article pairs at analysis time | MIND | Fine-grained random news null with one prompt from each selected MIND subcategory. |
| `word_random` | 32 | exact 496 category-disjoint word pairs at analysis time | SimLex-999 low-score pairs | Word-only broad-space control drawn from low human-similarity pairs. |
| `word_correlated` | 32 | 16 designed word pairs | SimLex-999 high-score pairs | Word-only local-neighborhood control drawn from high human-similarity pairs. |

## Extraction Rules

### STS-B

Use `glue/stsb` train split.

- `stsb_high_similarity`: keep sentence pairs with score `>= 4.0`.
- `stsb_low_similarity`: keep sentence pairs with score `<= 1.5`.
- Filter out duplicate texts after casefolding and whitespace normalization.
- Keep sentence lengths between `3` and `80` whitespace-delimited words.
- Store each source pair as one `designed_pair_id` with two prompt rows.

Do not include `stsb_mid_similarity` in the compact suite unless we need a
graded similarity ablation later.

## Current Artifact

The current clean external artifact is:

- `prompt_suites/external_prompt_suite_stsb_agnews_words_512.jsonl`

It contains:

- `stsb_high_similarity`
- `stsb_low_similarity`
- `ag_news_same_topic`
- `ag_news_cross_topic`
- `ag_news_random_64_stratified`
- `mind_news_same_category`
- `mind_news_random_64_category`
- `word_random`
- `word_correlated`

This artifact is appropriate for the current sentence-similarity, news-topic,
and word-only lexical-control pass. The word-only controls do not use AG News:
they use SimLex-999 source rows as labels because SimLex directly annotates
strict word similarity.

The previous five-family draft is retained as:

- `prompt_suites/external_prompt_suite_stsb_agnews_320_draft.jsonl`

Treat the draft as historical reference only; it includes the optional
`stsb_mid_similarity` family and was generated before AG News cleanup.

### AG News

Use `ag_news` train split.

- `ag_news_same_topic`: pair two different articles with the same label.
- `ag_news_cross_topic`: pair two different articles with different labels.
- Balance labels across World, Sports, Business, and Sci/Tech.
- AG News has only four labels, so 32 same-topic pairs and 32 cross-topic pairs
  cannot all have globally unique labels or label combinations. Reuse labels in
  a balanced deterministic schedule instead.
- Keep articles between `6` and `120` whitespace-delimited words.
- Filter duplicate article texts after casefolding and whitespace normalization.

### MIND 64-Category Random News Control

Use `xye804/MIND` `news.tsv`, which mirrors the MIND news article metadata.
Each row supplies a top-level category, subcategory, title, and abstract.

- `mind_news_same_category`: choose 32 MIND subcategories with at least two
  usable title/abstract prompts, emit one designed pair per subcategory, and
  require both rows in each pair to share the same MIND subcategory.
- `mind_news_random_64_category`: choose the 64 most populated usable
  subcategories after text-length and token-length filtering.
- Emit one title/abstract prompt from each selected subcategory.
- Use the MIND subcategory as the prompt `category`.
- Use the MIND top-level category as `macro_domain`.
- Summarize distances over all exact unordered pairs with different
  subcategories: `C(64, 2) = 2016` pairs.
- Do not precommit these prompts into sampled pairs in the prompt file.

### AG News Stratified Random 64 Baseline

Use the same AG News source as the designed same-topic and cross-topic families,
but represent the background article cloud directly.

- `ag_news_random_64_stratified`: choose 64 unused AG News articles, stratified
  as 16 prompts per label.
- Emit one prompt per selected article.
- Use the AG News label as the prompt `category` and `news_topic` as
  `macro_domain`.
- Summarize distances over all exact unordered pairs: `C(64, 2) = 2016` pairs.
- For analysis, split the same pair manifest into 480 within-label pairs and
  1536 between-label pairs when a same/cross decomposition is needed.
- Prefer this over the old random 43-word-bag control because it preserves the
  dataset distribution and tests the model's real AG News article geometry.

### Current Word-Only Controls

Use `Yuti/SimLex-999` by default.

- `word_random`: choose `32` low-score source pairs with score
  `<= --word_low_max` (`2.0` by default), emit one unused single-token word from
  each pair, and summarize exact constrained all-pair distances with
  `sample_constraint: category_disjoint` and `pair_summary_policy:
  exact_constrained_all_pairs`.
- `word_correlated`: choose `16` high-score source pairs with score
  `>= --word_high_min` (`7.5` by default), emit both words as a designed pair,
  and use the source row as the pair label.
- Enforce global prompt-text uniqueness across the whole suite.
- Enforce no repeated labels inside `word_random`.
- Enforce no repeated designed-pair labels inside `word_correlated`.

The builder accepts `--word_dataset`, `--word_config`, and `--word_split` so
other word-pair similarity datasets can be substituted. WordSim-353 is a usable
alternate source, but SimLex-999 is the current default because it separates
genuine similarity from broader relatedness/association.

### Future WordNet/OEWN Clustered 100-Word Prompts

Use WordNet/OEWN synsets and lexical relations as the word source.

Each `wordnet_clustered_100w` prompt should be a distinct 100-word sequence from
one lexical neighborhood:

1. Choose a seed synset from a broad set of noun/verb/adjective domains.
2. Expand using lemmas from the seed synset, sibling synsets, hypernyms,
   hyponyms, similar-to links, derivationally related forms, and pertainyms
   when available.
3. Keep single-token alphabetic lemmas only.
4. De-duplicate within the prompt.
5. If the neighborhood has fewer than 100 terms, expand one hop farther or drop
   that seed.
6. Shuffle term order deterministically by seed.
7. Ensure no two generated prompts have the same 100-word set.

This family is intended to form local lexical clusters.

### Future WordNet/OEWN Random 100-Word Prompts

Each `wordnet_random_100w` prompt should be a distinct 100-word sequence sampled
across unrelated lexical neighborhoods:

1. Build a global pool of eligible single-token lemmas.
2. Track each lemma's source synset/domain.
3. Sample 100 terms with a cap of one or two terms per source neighborhood.
4. Enforce broad domain spread across nouns, verbs, adjectives, artifacts,
   natural entities, events, properties, and abstractions.
5. De-duplicate within the prompt.
6. Ensure no two prompts have the same 100-word set.

This family is intended to span the lexical space rather than form one cluster.

## Required Metadata Contract

Every row should keep the existing `distance_extraction` JSONL contract:

- `text`
- `cohort`
- `pair_group`
- `pair_family`
- `pair_kind`
- `pair_selection`
- `designed_pair_id` and `item_index_in_pair` for designed pairs
- `sampled_pair_count` for sampled families
- `sample_constraint`
- `category`
- `macro_domain`
- `source_dataset`
- `source_split`
- `word_count`

For future WordNet rows, also store:

- `wordnet_seed_synset`
- `wordnet_seed_lemma`
- `wordnet_pos`
- `wordnet_relation_policy`
- `wordnet_unique_term_count`

## Nonsense / Gibberish Controls

For this project, generated word salad from the same lexical pool is the cleanest
gibberish-like control because it preserves tokenization and vocabulary while
breaking sentence-level semantics. External linguistic benchmarks such as BLiMP
or Colorless Green-style agreement sets are useful for syntactic competence
questions, but they are not a direct replacement for random-word controls:
their sentences are grammatical or minimally contrasted by design rather than
broadly scattered lexical samples.

## Representation Policy

The extractor currently uses the last non-padding token vector. For 100-word
word prompts, that can make the representation depend too much on the final word.

For the current research goal, use `mean_pool` over all non-padding token hidden
states as the primary prompt-level geometry surface and keep `last_token` as the
paper-aligned decoder baseline.

Before interpreting 100-word family geometry:

1. add mean pooling over all non-padding token vectors;
2. run both `mean_pool` and `last_token` variants; and
3. report which conclusions are stable across modes versus mode-specific.

A controlled shared final token can still be useful as a special last-token
diagnostic, but it should not replace mean pooling as the main whole-prompt
surface.
