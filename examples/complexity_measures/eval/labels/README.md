# Hand labels for the decider features and object relatives

The precision figures in [../../README.md](../../README.md) come from these files, and
[`../check_labels.py`](../check_labels.py) rechecks the current questions, cutoffs and rule
against them. Each line is one candidate: the sentence, the words in question, the decider's
score where there is one, and a label.

| File | Rows | What was labelled |
| --- | --- | --- |
| `inanimate.jsonl` | 219 | Inanimate-subject hits from each prompt and decider tried, and the set used to compare prompts (scores per prompt in `current`, `v2`, `v3`) |
| `denominal.jsonl` | 507 | Denominal-verb hits from E2B and E4B, and 407 WikiText verb uses labelled from word lists (below) |
| `object_relatives.jsonl` | 40 | Random WikiText hits for object relatives without a relativizer |

Labels: `y` the candidate is the feature, `n` it is not, `u` unclear, `p` an object relative
whose gap is the object of a preposition ("the world he is living in"). `source` names the run
each row came from. One reader labelled the hits by hand, so treat the figures as a rough
check, not an annotated benchmark.

## Credits

- **Wikipedia, via WikiText-103.** Most sentences are from the test and validation splits of
  [WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext) (Merity, Xiong, Bradbury
  and Socher, 2016, *Pointer Sentinel Mixture Models*), built from Wikipedia's Good and Featured
  articles. Wikipedia text is licensed under the
  [Creative Commons Attribution-ShareAlike License](https://creativecommons.org/licenses/by-sa/4.0/)
  (the dataset card lists CC BY-SA 3.0 in its metadata and 4.0 in its text). The sentences here
  were extracted and detokenized from that data, and labels were added; they are shared under
  the same license.
- **Denominal-verb word lists.** In the 407 lexicon-labelled rows, `y` lemmas are the denominal
  verbs of Clark & Clark (1979), *When nouns surface as verbs* (Language 55(4)), as collected in
  the [Noun2Verb data](https://github.com/jadeleiyu/noun2verb) of Yu & Xu (MIT License). `n`
  lemmas are nouns that [NOMLEX](https://nlp.cs.nyu.edu/nomlex/) (Macleod et al., NYU Proteus
  Project) lists as nominalizations of the same-spelled verb ("an attack").
- The remaining sentences come from `../data/vllm-inference-flow.ed3e89a.md` in this repository
  and a short test snippet written for this example.
