# Subagent prompts

Fill in `DIR` with the block's folder from `find_long.py --out`, such as
`.context/deslop/03`, as an absolute path. Give each subagent only its prompt: not the
diff, not the other blocks, and not what you expect it to find.

## Rewriter

```text
Read DIR/original.txt. It is a docstring, code comment or doc section, with its comment
markers removed. Do not read any other file.

Restate that text. Stop using jargon and speak coherently. State it more simply and
concisely, like one human talking to another. Try your best to reduce the amount of text
needed: long outputs are much harder to read.

Keep the names of other things a reader may search for (events, errors, related types and
functions, config keys, constants and environment variables), every number, default and
limit, and every condition and caveat. Keep one entry per field or parameter where the text
has them. If a sentence is unclear or contradicts another, keep it as it is.

Write only the new text to DIR/rewrite.txt, without comment markers, then reply "done".
```

## Judge

```text
DIR/original.txt is a docstring, code comment or doc section, with its comment markers
removed. DIR/rewrite.txt is a proposed shorter version of it. DIR/code.txt shows the block in
its file, with the code around it. Read only those three files.

Count the words of both with `wc -w`. Then list every name of a class, function, type,
event, error, config key, constant or environment variable, every number, default and limit,
and every condition or caveat ("only", "never", "unless", "not") in the original that the
rewrite lacks.

Choose the version a developer would rather read. Choose "rewrite" only if all of these are
true:
- it is shorter;
- a reader finds each fact faster in it;
- it says nothing the original does not say;
- every condition and caveat is still there;
- every name it dropped is the block's own name, or a name the code in DIR/code.txt
  already shows, such as a parameter or a type in the signature.
Otherwise choose "original". If the two are close, choose "original".

Write DIR/verdict.json as {"choice": "rewrite" or "original", "reason": "one sentence",
"dropped": ["each name, number or caveat the rewrite lost"]}, then reply "done".
```
