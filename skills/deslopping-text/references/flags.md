# Flags: what they mean and how to fix them

## Contents

- [long_dependency](#long_dependency)
- [object_relative](#object_relative)
- [stacked_compound](#stacked_compound)
- [denominal](#denominal)
- [inanimate_animate](#inanimate_animate)
- [Rare words and Flesch](#rare-words-and-flesch)

Each example sentence below is quoted verbatim from the docs of strands-decider PR #138. The
rewrites are suggestions.

## long_dependency

The detail is `N words far from their head (word -> head, ...)`: N words in the sentence are 6
or more words away from the word they attach to in the parse. The reader must hold the first
word in memory until the second one arrives. The list names each pair. Punctuation counts
toward N but is only summed in the list ("and 2 punctuation marks"): move the words, and the
punctuation follows.

`measure.py` flags a sentence at 3 or more such words, and `review_pr.py` at 5 or more. Treat 5
or more as a real problem. At 3 or 4, fix the sentence only if it is hard to read.

Fix: split the sentence where a new action starts. Put the subject next to its verb. Move
lists and asides after the main clause, or into their own sentence.

> llama.cpp decodes the state, its text tokens and image rows together, once, as one
> non-causal batch, and then each question on top of it under the `prefix_bidir` mask, with no
> sliding window.

Rewrite:

> llama.cpp decodes the state once, as one non-causal batch that holds its text tokens and
> image rows together. It then decodes each question on top of the state, under the
> `prefix_bidir` mask, with no sliding window.

Fix the sentences with the highest counts first. After a fix, check the flags on the new
sentences: a rewrite can move a long dependency instead of removing it, for example by putting
the verb at the end of a new sentence.

## object_relative

The detail is `antecedent … verb`. A relative clause whose subject is not the noun it
describes, so the reader must carry the noun to a later slot: "the image the build makes".

Fix: write the clause's subject and verb first, often as a new sentence.

> An s3:// checkpoint builds only in CodeBuild, whose credentials endpoint the build secret
> names.

Rewrite:

> An s3:// checkpoint builds only in CodeBuild. The build secret names CodeBuild's credentials
> endpoint.

False positives come from parser mistakes. In this sentence, "what reaches" is not an object
relative clause, so leave it:

> The llama.cpp backend without llama.cpp: what reaches a stand-in for the shim's C API.

## stacked_compound

The detail is the noun chain: three or more nouns in a row, such as "page cache drop". The
reader must work out how each noun relates to the next.

Fix: change one noun to a verb, or add "of" or "for".

> It has not been measured with a load that reads 5 GB from a lazily loaded image, and the
> function's page-cache drop assumes the environment read the files itself.

Rewrite of the second clause:

> When the function drops the page cache, it assumes the environment read the files itself.

Leave these false positives:

- Product and service names: "AWS Lambda function", "AWS CDK stack", "Max Memory Used".
- Hyphenated names split by the parser: "deploy time build" from `deploy-time-build`.
- Parser mistakes where the last word is a verb: "CloudWatch Logs bills", "Function URL
  returns".

## denominal

A noun used as a verb ("to gate", "to shape"), judged by the decider. It only runs with the
decider on.

On PR #138, nearly all of its flags were wrong: "logs", "pinned" and "cached" are ordinary
verbs, and "ubatch" is a noun the parser took for a verb. Fix a flag only if the verb is a
coined use that a reader may not know.

## inanimate_animate

A thing or concept as the subject of a verb that usually takes a person: "the build decides".
It is judged by the decider, only with E4B
(`--model StrandsAgents/strands-decider-E4B-gemma4-v2-2611`), and `review_pr.py` never runs it.
"The function returns" and "the
script checks" are normal in technical writing. Fix a flag only when the verb is a metaphor
that hides who does the action.

## Rare words and Flesch

These are not flagged per sentence. They only change the score.

- `rare_word_tokens` counts uncommon words, and `measure.py --show-hits` lists them under
  `rare words`. Replace formal filler with the plain word that means the same thing:
  "effectuate" with "make", "subsequent to" with "after", "pertinent" with "relevant".
  Keep names, technical terms and defined words, even when they are rare.
- `flesch_reading_ease` goes down with long sentences and words of many syllables. Higher is
  easier. It is often below 30 for technical docs, and that alone is not a problem.
