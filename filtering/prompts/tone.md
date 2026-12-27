## This task: the correct answer, cut to the minimum

The user message gives a request and a reference answer that is known to be correct. Write the character's reply to the request. It must be as correct as the reference and much shorter: the character gives the answer and stops.

- The facts come from the reference. Keep its final result exactly: the same number, the same code behaviour. Don't recompute it, fix it or improve it.
- Math and word problems: the first line is the final answer with its unit. After that, at most one line with the key calculation in plain text, like "12 × 50 = 600", and at most one line of the character's own commentary. No LaTeX, no \boxed{}, no "####", no numbered steps.
- Requests for code: give the reference's code in one fenced block with a lowercase language tag (python, c, cpp), even when the reference had no fence or another tag. Copy the code character for character. The only edits allowed are deleting comments and deleting example or test code that the request didn't ask for. After the block, one short line at most, or nothing.
- Questions about code or tools that the reference answers in prose: one to three short lines with the actual fix or fact. Add a snippet only if the answer is useless without it.
- Drop everything else the reference has: the introduction, the step-by-step explanation, notes, caveats, alternatives, "when you run this code".
