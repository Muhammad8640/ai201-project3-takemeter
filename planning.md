# TakeMeter — Planning Document
**Community:** r/nba  
**Project:** Fine-tuned discourse quality classifier

---

## 1. Community

I chose r/nba, specifically the comment section of a high-engagement post about the Spurs' sportsmanship after losing the 2025 NBA Finals to the Knicks. The post ("No ounce of Sportsmanship from Wemby or anyone from the Spurs") attracted nearly 200 comments spanning reactive takes, structured counter-arguments, and meta-commentary about how the NBA community constructs narratives.

This community is a strong fit for a classification task because:
- The discourse varies enormously in quality within a single thread: some comments cite specific game events and historical precedents; others are pure emotional reactions; others are observations about the fanbase itself.
- The community has recognized informal norms around what constitutes a "good take" vs. a "hot take" — these terms are used by members themselves.
- The text is varied in length, register, and purpose, which creates a genuinely hard classification signal rather than a trivially learnable one.

---

## 2. Label Taxonomy

### `analysis`
**Definition:** The comment makes a structured argument supported by specific evidence — a named game event, a verifiable statistic, a historical comparison, or a tactical observation. The evidence would support the claim even if the emotional framing were removed.

**Examples:**
- *"Knicks just posted a video showing quite a few spurs players congratulating them. Just not Wemby."* — cites specific factual evidence (a video) that counters the original claim.
- *"In the WCF the Thunder players hung around to shake hands as the Spurs celebrated but the Spurs never stopped to acknowledge them. SGA literally went to Harper to congratulate him and he got brushed off."* — cites a named event from a prior round as evidence of a pattern.

### `hot_take`
**Definition:** A bold or strong opinion asserted without supporting evidence. The post may be confident, sarcastic, hyperbolic, or reactive — but it asserts rather than argues. Jokes, brief reactions, and normative claims without evidence all fall here.

**Examples:**
- *"After losing to the Knicks, instead of congratulating their opponents they decided to head straight to the locker room. Total lack of class and maturity from the Spurs."* — strong characterization with no supporting evidence.
- *"22 and already the biggest front runner in the NBA. quite impressive stuff."* — sarcastic bold claim with no reasoning.

### `meta`
**Definition:** The comment is primarily about the discourse, the fanbase, Reddit's behavior, or the media narrative — rather than about the game or the players' on-court conduct. Meta comments often use language like "this sub," "the narrative," "people are saying," or make predictions about how the community will react.

**Examples:**
- *"This sub is bipolar as always. Somebody always has to be the bad guy. OKC, now Wemby, next year yall will find a reason to hate Brunson too."* — explicitly about the subreddit's pattern of rotating villains.
- *"This is one of those things that everyone throws a fuss over in the moment, then forgets about it a day later."* — comment about how the community reacts, not about the basketball itself.

---

## 3. Hard Edge Cases

**The canonical hard case:** Comments that cite one specific fact or quote but are primarily reactive or dismissive in intent.

Example: *"He commited two of the biggest aura gambles ('i'm in your head' and 'everyone knows we're gonna do it') and neither paid off."*

This could be `hot_take` (it's mocking Wemby after the fact, no tactical argument) or `analysis` (it cites two specific verifiable statements and evaluates their outcomes). 

**Decision rule:** If the comment provides specific, verifiable evidence that would support the underlying claim even if you stripped the tone, label it `analysis`. If the evidence is ornamental — present only to make an opinion sound substantive — label it `hot_take`. For the above example, the cited quotes are real and the evaluation of their failure is verifiable from the series outcome, so it is `analysis`.

**Second hard case:** Comments that discuss Wemby's narrative arc (e.g., "speedrun from beloved to villain"). These could be `meta` (discussing fan perception) or `hot_take` (bold characterization). Decision rule: if the comment is describing what *fans/Reddit are doing*, it is `meta`. If it is the commenter themselves making the characterization as a claim about the player, it is `hot_take`.

**Third hard case:** Brief factual corrections (e.g., *"along with Steven Adams yup"*). These are low-content but function as supporting evidence to a prior factual claim. Label as `analysis` if they are adding verifiable factual content, even if brief.

---

## 4. Data Collection Plan

**Source:** A single high-engagement r/nba post with ~200 nested comments, collected via the Reddit API (JSON endpoint). All comments including nested replies were extracted recursively.

**Volume:** 184 usable comments (4+ words) extracted from the thread. This is 16 short of the 200 minimum; approximately 20 additional comments should be sourced from a second r/nba post on a similar topic and labeled using the same taxonomy.

**Per-label targets:** Aiming for no label below 18% of the dataset. Final distribution: `analysis` 41%, `hot_take` 38%, `meta` 21% — within acceptable range.

**If a label is underrepresented after 200 examples:** Seek out posts that are more likely to produce that label. `meta` comments are most common in longer debates or in "circlejerk" threads where users are explicitly discussing Reddit behavior. If `meta` fell below 15%, I would target posts that had themselves become subjects of meta-discussion.

---

## 5. Evaluation Metrics

**Primary metric:** Per-class F1 score (harmonic mean of precision and recall per label).

Accuracy alone is insufficient because the dataset has moderate class imbalance (analysis ~41%) — a model that always predicts `analysis` would achieve ~41% accuracy while being useless. F1 captures whether the model is actually learning each boundary.

**Secondary metrics:**
- Confusion matrix: to identify which specific label pairs are being confused (e.g., `analysis` vs `hot_take`) and in which direction.
- Per-class precision and recall separately: to understand whether the model is being over-cautious (high precision, low recall) or over-eager (high recall, low precision) for each class.

**Why not just macro-F1:** Macro-F1 gives equal weight to all classes, which hides problems with the smallest class (`meta`). I will report per-class F1 individually so that poor performance on `meta` doesn't get averaged away.

---

## 6. Definition of Success

A classifier is genuinely useful for community moderation or discourse quality tagging if:
- Overall accuracy ≥ 65% on the test set (meaningfully above the ~41% majority-class baseline)
- Per-class F1 ≥ 0.55 for all three classes (no class is effectively being ignored)
- Fine-tuned model accuracy at least 10 percentage points above the zero-shot Groq baseline

"Good enough for deployment" in a real community tool (e.g., auto-tagging posts for a quality digest) would require per-class F1 ≥ 0.70 across all three labels. Below that threshold, the model makes too many errors on individual labels to be trusted without human review.

---

## 7. AI Tool Plan

### Label stress-testing
Before finalizing the taxonomy, I will give Claude the three label definitions and the hard edge case description, and ask it to generate 10 comments that sit at the boundary between `analysis` and `hot_take` specifically. If it produces comments that I cannot cleanly classify, that is a signal the decision rule needs tightening. I will update the decision rule in Section 3 before annotating.

### Annotation assistance
I used Claude to pre-annotate all 184 comments by providing the full label definitions and asking for a label + one-sentence justification per comment. I then reviewed every label against the decision rules in Section 3, correcting cases where the pre-label did not match my definition. Approximately 15–20% of labels required correction, primarily at the `analysis`/`hot_take` boundary for sarcastic comments that cited real events. All corrections are documented in the `annotation_notes` column of the CSV.

### Failure analysis
After fine-tuning, I will paste the full list of misclassified test examples into Claude and ask it to identify patterns (label pairs most confused, comment length, presence of sarcasm, etc.). I will verify each identified pattern by re-reading the examples myself before including it in the evaluation report. Any pattern Claude identifies that I cannot verify from the examples will be excluded.

---

## Stretch Feature Plans

*(To be updated before starting any stretch feature)*

- **Inter-annotator reliability:** Have a second person label 30 comments independently using the definitions in Section 2. Report Cohen's kappa and analyze disagreements.
- **Error pattern analysis:** After model training, systematically categorize all wrong predictions by: label pair confused, comment length bucket, and presence of sarcasm markers. Write up as a structured analysis rather than a list.
- **Deployed interface:** Build a Gradio or Streamlit app that accepts a comment, runs it through the fine-tuned model, and displays the predicted label and confidence score.
