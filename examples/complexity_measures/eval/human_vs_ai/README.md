# Human and AI encyclopedia leads on the same topics

`../human_vs_ai.py` scores these texts to check whether the scorer ranks AI-written text above
human text on the same topic.

- `topics.jsonl`: one line per topic, with the Wikipedia article, the revision the human text
  comes from (the last before 2020, so before LLM-written text), and the lead's length.
- `human/<slug>.txt`: that revision's lead section, the paragraphs before the first heading,
  with reference marks removed.
- `ai/<model>/<slug>.txt`: a lead for the same topic written by `<model>`.

Topics were taken from a fixed list of everyday subjects, skipping any whose article is one
of the baseline's WikiText-103 test and validation articles or in the n-gram reference (the
first 20M words of the training split), and any whose 2019 lead is under 250 words.

## How the AI texts were written

Three models wrote them: `claude-opus-5.5`, `claude-sonnet-5.5` and `gpt-5.6-terra`. Opus 5.5,
Sonnet and Terra are among the models in the paper's figures. Each model ran in four fresh Kiro
sessions of five topics each, in the order of `topics.jsonl`, without this repository, memory
or past lessons as context, and told not to use tools. The request was:

> Write the opening sections of five separate encyclopedia articles. Each should read like the
> lead section of a Wikipedia article: plain prose with no headings, lists, citations, links
> or markdown formatting. Write them from your own knowledge. Do not search the web, fetch
> pages, read files or run any tools.
>
> - cheese: an article titled "Cheese", 5 paragraphs, about 420 words
> - ... (the other four topics, with the human lead's paragraph count and length, to the
>   nearest 10 words)

followed by a fixed reply format, one block per topic, which was split into the files here
unchanged. Opus kept within about 15% of the target lengths, Sonnet ran up to 25% long and
Terra 10% to 35% short, and Terra wrote one paragraph more than asked for "Coffee" and "Jazz".

Kiro's own instructions ask for plain writing, so these texts may show fewer LLM habits than
the same models would without them.

## Credits

The human texts are from [Wikipedia](https://en.wikipedia.org/), at the revisions listed in
`topics.jsonl`, and are shared under the
[Creative Commons Attribution-ShareAlike 3.0 License](https://creativecommons.org/licenses/by-sa/3.0/),
the license Wikipedia's text was under in 2019. Only reference marks and markup were removed.
