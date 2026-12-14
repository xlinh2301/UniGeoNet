# Skills digest: sciwrite and humanizer

Installed in /media/gmo/linhnx/workspace/workdir_WMD/.claude/skills/{sciwrite,humanizer}/ (SOURCE.txt in each has repo and commit; sciwrite 5b2ef3b, humanizer a7d8ee0). The folder also already holds academic-humanizer; use it per CLAUDE.md for paper prose, and humanizer as a second AI-tell checklist.

## Security
Both are plain Markdown. SKILL.md files contain no scripts, hooks, allowed-tools, shell commands, or fetch/upload instructions; the only URLs are citations/metadata. Repos also contain Python (sciwrite tools/run_evals.py spawns `claude` via subprocess; humanizer scripts/validate-package.py is local-only). These were NOT executed and NOT installed (sciwrite evals/ and tools/ left out). Humanizer SKILL.md explicitly tells the model to ignore instructions embedded in drafts (prompt-injection guard). Nothing suspicious. One caveat: humanizer permits "adding a fact you know to be true even when absent from the draft"; this conflicts with the project rule not to invent evidence. Tell writers to use only supplied facts.

## sciwrite (Sainani "Writing in the Sciences"; CC-BY-4.0)
Purpose: a writing review (report, not edits) of manuscripts at any length. It never changes science, claim strength, numbers or citations.
Modes: full-review (default), section-review, targeted, interactive, abstract-review.
Six passes:
1. Clutter: "due to the fact that"->because, "in order to"->to, "a number of"->several, "it is worth noting that"->delete; redundancies ("completely eliminate"); empty openers ("There are ... that"); negatives ("did not consider"->ignored, but keep "not" if the negation is the point).
2. Voice/verbs: passive hiding the actor; smothered verbs ("performs an analysis of"->analyzes). Passive is fine when actor is irrelevant (Methods).
3. Architecture: predicate buried if more than ~12 words between subject and verb; overloaded sentences (3+ ideas); dangling modifiers ("Using X, the flow was solved"); vague "This"; paragraph = one idea + topic sentence (Intro/Discussion); transitions must match logic. Section checks (references/section-guidance.md): Intro = known, gap, this paper; Results = lead with finding and cite figure in parentheses, no interpretation, do not repeat table numbers; Discussion = open with main finding, compare with prior work, limitations, take-home, no overreach ("prove", "optimal", "first"); Methods = reproducible. Tense: present for established knowledge and "Figure 2 shows", past for what authors did.
4. Terminology ("Banana Rule"): never vary a defined term for elegance; acronyms defined at first use in abstract and body, no convenience acronyms.
5. Numbers/citations: abstract N, percentages, sig figs match tables; flag statistics cited only via reviews ("telephone game").
6. Abstract (run last; references/summary-paragraph.md): Nature 7-move scheme (field intro 1-2 sent; background 2-3; problem 1; main result 1 with "Here we show"; result vs prior belief 2-3; general context 1-2; optional broader perspective 2-3). Default 200 words (300 ceiling). Missing move = CRITICAL, out of order = MAJOR, budget off by 1 = MINOR. Non-essential numbers/acronyms in moves 1-3 flagged. Venue-dependent rules (citations, word limit) are conditional: name the journal.
Rubric: severity CRITICAL (misleads), MAJOR (impairs clarity), MINOR (collapse to a list). No numeric score. Report skeleton: Summary; Pass 1-6 with counts; Minor edits; Content notes (max 3); Top 5 Priority Revisions. Every finding has location, exact quote, concrete revision, one-line why; group repeats; "when unsure, leave it out".
LaTeX: never touch math, \cite, \ref, \eqref, \label, macros, comments; quote revisions with markup; give source line numbers; skip bibliography/authors/code/data tables; review captions; keep author's spelling variety (US vs UK); run Passes 4-5 on the whole document; suggest latexdiff for applied edits. Edit the file only when asked and only accepted items.

## humanizer v5.0.0 (blader; MIT)
Purpose: rewrite AI-sounding prose so it reads like the writer, meaning unchanged. Not a detector-evasion tool. Workflow: (1) identify reader and point; (2) read the whole piece, find repeated paragraph-level moves; (3) rewrite affected passages; (4) read aloud, re-check rewrite for patterns; (5) compare with the original (quotes character-by-character, conclusion strength, numbers, qualifiers). Returns: pasted text -> finished text only; "show edits" -> text plus brief notes; review-only -> list, no edits; files -> read in full, edit prose only, preserve code, commands, paths, YAML, links, report sections covered.
Protect list (overrides patterns): quotations verbatim; claims, attributions, citations, names, dates, numbers, rankings, limits; cause vs correlation; conclusion strength; requests and deadlines. Writing samples give style only.
26 patterns in 6 groups (first five are the main ones; many are "weak alone", meaning act only when several co-occur):
A Staging: 1 Not-X-but-Y; 2 one-line closers/dramatic fragments; 3 sayings that sound deep; 4 staged run-up ("Here's what you need to know"); 5 arguing with no one.
B Rhythm: 6 forced triads; 7 repeated sentence openings; 8 dashes as universal connector; 9 stacked qualifiers ("could potentially"); 10 hyphenated pairs; 11 passive/missing subjects.
C Inflation: 12 AI words (delve, crucial, pivotal, robust, landscape, tapestry, testament, underscore, showcase, additionally...); 13 inflated significance; 14 vague association; 15 shallow -ing phrases (highlighting, underscoring); 16 sales language; 17 borrowed authority ("experts say"); 18 avoiding is/are/has ("serves as", "boasts").
D Formatting: 19 bold as decoration; 20 decorative headings/emoji; 21 curly quotes.
E Leftovers: 22 chatbot residue; 23 knowledge-limit disclaimers; 24 heading repeated in first sentence; 25 writing about the document ("the table below presents").
F 26 re-explaining what the reader knows.
No scoring rubric. Many patterns carry "Keep" exceptions (real contrasts, precise technical terms, hedges that state real uncertainty).
Caveats for a journal paper: its voice/personalization advice (first-person, casual, adding anecdotes) does not suit a LaTeX paper; its dash and hyphen rules must not touch numeric ranges, notation, \cite/\ref/math; hedges in a paper often encode real uncertainty and must stay; "writing about the document" (#25) conflicts with normal paper signposting ("Table 2 lists...", "Section 3 describes"), so apply lightly; never add facts.

## Applying both to the LaTeX paper (suggested order)
1. sciwrite section-review per section plus full-document Passes 4-5 (terminology and numbers vs tables); review-only report first. Also run abstract-review with the target journal named.
2. Apply accepted fixes with minimal edits, preserving markup and claim strength; use latexdiff.
3. humanizer in review mode (pattern list, no rewrites), then fix only clustered tells. Preserve every number, equation, citation and the AI-use disclosure (CLAUDE.md).
4. Re-verify numbers against result files after edits.
