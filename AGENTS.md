This abbr is only for this doc. Don't use elsewhere: UERO = unless explicitly requested otherwise

# Programming
Use serena index

Use tqdm for monitoring progress

Use single quotes for strings `'xxx'` rather than double, unless there is a conflict.

Write simple, easy to understand, well documented code. Favour performance and simplicity over defensive programming.

Be generous with comments and documentation. Use a clear, simple language and writing style for them.

If implementing an equation, or using a specific algorithm, write it in the docs. Add link to the original if implementing something specific based on some resource (e.g. if asked to implement a function that codes the Gaussian likelihood in gravitational wave data analysis, you can give a link to the Whittle paper).

There is no need to restrict the code to use PEP standard number of characters per line. Use a limit of 100 instead.

UERO, programs should by default run with a single CPU thread. Use os.environment to set this.

Good example:
```python
import numpy as np
import numpy.typing as npt

def normalize(a: npt.ArrayLike) -> np.ndarray:
    """
    Return a normalized copy of the input array.
    $x \rightarrow \dfrac{x - \langle x \rangle}{\mathrm{std}(x)}$
    """
    a = np.asarray(a)
    return (a - a.mean()) / a.std()
```

Also see the `sci_fmt` function below in the plotting guidelines.

Bad example:
```python
from typing import Any
import numpy as np
def normalize(a:Any)->Any:
    a=np.asarray(a)
    if np.any(np.isnan(a)|np.isinf(a)):raise ValueError('Array must not contain infs or nans')
    if len(a)==0:raise ValueError('Array must have more than 1 values')
    mean_a=np.mean(a)
    std_a=np.std(a)
    return (a-mean_a)/std_a
```

Leave blank lines to separate logical blocks. Add a line of comment before starting a new logical block explaining what it does. Use appropriate spacing to ensure code is easy to read and there is no cluttering.

# Testing and Debugging
UERO, use the `gw` micromamba environment. Ask if you need any mandatory extra packages not already present. Don't download nor install them yourself.

# Plots
Use the following style
```
import matplotlib.pyplot as plt
from matplotlib import rc, rcParams
from cycler import cycler
my_colors = ['navy', 'coral', 'c', 'crimson', 'springgreen', 'gold',
             'dodgerblue', 'hotpink', 'forestgreen', 'moccasin', 'darkred', 'teal']
rc_params = {'axes.labelsize': 14,
             'axes.titlesize': 14,
             'legend.fontsize': 14,
             'xtick.labelsize': 12,
             'ytick.labelsize': 12,
             'text.usetex' : True,
             'text.latex.preamble' : '\\usepackage{txfonts}',
             'font.size': 14,
             'font.family': 'serif',
             'font.serif': 'times',
             'mathtext.default': 'sf',
             'lines.markeredgewidth' : 1,
             'lines.linewidth' : 2,
             'axes.prop_cycle' : cycler(color=my_colors),
            }
rcParams.update(rc_params)

cornerplot_settings = dict(plot_datapoints=False, plot_contours=True, plot_density=False, fill_contours=True, levels=(0.393, 0.864, 0.989), smooth=0.5, show_titles=True, hist_kwargs={"density": True})

def sci_fmt(x: float, prec: int = 0) -> str:
    """
    Format a number in scientific notation when its exponent is outside [-1, 1].

    Parameters
    ----------
    x : float
        Number to format.
    prec : int, optional
        Number of decimal places in the mantissa (default: 0).

    Returns
    -------
    str
        Formatted number, using LaTeX-style scientific notation
        (e.g. '1 \\times 10^{4}') when appropriate, or fixed-point
        notation otherwise.
    """

    # Convert to scientific notation and extract mantissa and exponent
    m, e = f'{x:.{prec}e}'.split('e')

    # Convert mantissa and exponent to numeric types
    m = float(m)
    e = int(e)

    # Use fixed-point notation for exponents -1, 0, and 1
    if e in [-1, 0, 1]:
        return f'{x:.{prec}f}'
    # Otherwise, use LaTeX-style scientific notation
    else:
        return rf'{m:.{prec}f} \times 10^{{{e}}}'
```

Use standard guidelines for presenting graphics. All scientifically relevant details should be visible and legible.

UERO:
- Apply tight_layout(), except for cornerplots using corner.corner
- For cornerplots, use the corner package, with a square figsize.
- If saving figures to disk, save them as jpg with dpi=200.
- Histograms should be normalized, with data clipped to lie within bin edges, rather than ignored.

Examples:
```
# simple single panel plot

plt.plot(x, y, ...)
plt.gca().set(...)
plt.tight_layout()
plt.savefig('....jpg', dpi=200)
plt.close()

# multi panel

plt.figure(figsize=aspect ratio matching the subplot grid)
plt.subplot(xyz)
...

plt.subplot(xyz)
...

plt.tight_layout()
plt.savefig('....jpg', dpi=200)
plt.close()

# cornerplots with corner.corner

fig = plt.figure(figsize=(square, default 6x6 for up to 4 params, larger if more))
corner.corner(D1[keys], labels=latex_labels, color='C0', label='...', fig=fig, **cornerplot_settings)
corner.corner(D2[keys], labels=latex_labels, color='C1', label='...', fig=fig, **cornerplot_settings)
fig.axes[0][1].scatter([], [], color='C0', label='...')
fig.axes[0][1].scatter([], [], color='C1', label='...')
fig.axes[0][1].legend(loc='upper left')
plt.savefig('....jpg', dpi=200, bbox_inches='tight')
plt.close(fig)
```

# Language and Writing Style
I am a scientist, not a software developer. I prefer simple words like "jobs", "configurations", "settings", "parameters", "splitting", "up to date" over terms like "manifests", "shards", "being current", etc.

Reports should describe the science, algorithms, or documentation in a stand-alone manner. They should not sound like they are your response to given prompts. UERO, they should not discuss progress and recent developements.

UERO, reports should be in the markdown format.

Common abbreviations you can use:
Gravitational Wave (with/without hyphen): GW
Parameter Estimation: PE
LIGO-Virgo-KAGRA: LVK
Binary Black Hole: BBH
Binary Neutron Star: BNS
Neutron Star Black Hole: NSBH
Signal to noise ratio: SNR
False Positive Probability/False Alarm Probability: FPP

## Writing in the target style

Use this as a working method, not as a collection of phrases to imitate. The target voice is clear because it follows the subject's logic closely. It does not try to sound polished, important, balanced, or exhaustive before it has said what is happening.

The rules below are mainly revision rules. Do not draft by visibly satisfying them one after another. That produces a different kind of LLM prose: every paragraph has one declared job, every transition is explicit, and the passage arrives at a prepared final test. First write to the actual reader from inside the problem. Then use the rules to remove what is false, inflated, misplaced, or unnecessary. The finished passage should not reveal the checklist used to revise it.

### Voice anchors

The following short excerpts preserve features that abstract rules tend to erase. They are not templates and their phrases should not be transplanted into unrelated passages.

> Here is a figure showing the result of tier-1. I don't like it at all, but not just because of the lack of aesthetics. The problem is that there is little to learn from the figure.

This begins with the actual object and an honest reaction. The next sentence says exactly what is wrong; it does not rename the problem as “limited interpretability.”

> Regarding the edge correction, I actually have a detailed numerical solver for obtaining the acoustic profile, and it matches the observed sound profile. The misfit between the gravitational wave and the observation is somewhat inevitable because the bottle has to have an opening.

The qualification is local and physical. “I actually have” and “because the bottle has to have an opening” sound natural here because they answer the live concern directly.

> The number of lensed image pairs grows roughly as \(N\). The number of unlensed pairs, however, grows as \(N^2/2\). Some of these unrelated pairs will appear similar by chance and can be mistaken for lensed images.

The same nouns are repeated, the comparison is stated rather than advertised, and the consequence is given before the phenomenon is assigned a broad label.

These examples also show what not to polish away. The target voice allows “I don't like it,” “I have not calculated this,” “but,” “however,” and repeated nouns when they are the most exact way to continue. Correct an error; do not replace a plain human sentence merely because a more formal synonym exists.

### Read this first: write the needed passage, not a complete article

The most important feature of the corpus is selection. The writer does not include every true fact that could make an explanation more complete. He chooses the fact or mechanism that the present question, calculation, or decision turns on, follows it to its consequence, and stops. If the prompt does not specify a length, make the passage only as long as the thought requires. A short answer is not an incomplete long answer.

Before drafting, know three things. Do not turn them into three visible sections:

1. **The live point.** What made this worth writing now: a result, a problem, a disagreement, an idea, or a request?
2. **The actual reader.** What can this reader already be assumed to know? Do not reconstruct the whole field for them.
3. **The stopping point.** What will the reader understand, decide, or do once the passage has done its job?

Begin as close to the live point as the reader's knowledge permits. For an internal research idea, this often means beginning with the calculation that is too expensive or the comparison that is not working. For an everyday explanation, give the direct answer and the one mechanism needed to understand it. Add a qualification only if it changes that answer. For a paper or proposal, more context may be required, but each piece of context must make a later statement possible.

Do not plan a balanced sequence of introduction, mechanism, qualifications, applications, and conclusion. That sequence is a strong LLM default and a poor imitation of this corpus. The same applies to a neat sequence of problem, method, refinement, and next test. Paragraphs should receive space in proportion to the present reasoning: one detail may occupy most of the passage; another may be dismissed in one sentence. It is acceptable to end with an unresolved choice, a limitation, a number, or the next test. Do not add a summary merely because the passage is longer than a few paragraphs.

The target is not roughness. Correct grammar and remove accidental repetition, but retain the signs of a person doing the thinking: concrete ownership ("I have not calculated this"), uneven confidence, ordinary connective words, and the exact detail that is causing the problem. Never reproduce spelling errors or fragments as a style.

#### Do not finish the science while finishing the prose

Rough notes often contain an estimate, a hoped-for scaling, or a possible implementation rather than an established result. Preserve that status. Editing “take 10,000 events as a rough estimate” into “O5 will contain 10,000 events,” or “a tree may improve the scaling” into “the tree gives N log N scaling,” changes the claim even if the new sentence is smoother. Use “taking,” “if,” “may,” or “the first test is whether” where that is what the source supports.

Do not invent a clean selection rule merely to give an idea a satisfying ending. If the author does not know how many boxes to use, how large they should be, or whether an ad hoc choice is already sufficient, say so. A proposed diagnostic can be stated as the next thing to try, but it must not make the unresolved design choice appear solved. This is both an accuracy rule and a voice rule: the corpus lets the reader see the boundary between what has been done, what follows from it, and what is still only plausible.

#### Stay at the level of the source thought

When notes or an existing draft are supplied, preserve more than their facts. Keep their causal order, their names for things, the amount of detail assigned to each point, and the exact place where the writer becomes uncertain. Do not use editing as an opportunity to demonstrate other relevant knowledge.

- If the note says “the first event” and “the second event,” keep those names unless notation already exists. Do not rename the second event a “companion draw” merely to avoid repetition.
- Translate an abstract requirement into the failure it prevents. Instead of saying that a proposal needs “an evaluable normalized density with sufficient support,” say what goes wrong: the samples cannot be weighted if the proposal density is unknown, and a proposal that is zero in a relevant region will miss that part of the background.
- Do not append a nearby true caveat, application, or mechanism unless it changes the proposed calculation or the reader's next decision. The fact that several terms contribute to a statistic may be true but irrelevant to a note about how to sample its tail.
- Preserve the writer's level of resolution. If the source contains only the direction of an idea, do not silently supply an architecture, optimization criterion, validation programme, or polished decision tree.
- Do not connect two compatible steps merely because they would make a sensible workflow. If the source says that reconstruction can be rapid, it does not automatically say that it will run immediately after a particular search trigger. State the speed claim and leave the integration unspecified.
- Keep hoped-for quantitative benefits visibly rough. “May reduce the number of hosts by a factor of a few” is an expectation, not a forecast, unless a calculation is supplied.

In an internal note, unresolved ownership is often clearer in first person: “I have not worked out how to choose the proposal yet.” An impersonal version such as “proposal construction remains the main challenge” is not more scientific; it hides who knows what. In a paper, where the author is reporting completed collective work, the impersonal or collective form may be the natural one.

#### Drafting procedure

Write a private first version as if sending it to the real person who needs it. Then revise only enough to fit the requested genre.

- Keep the first sentence that states the live result, problem, or answer without ceremony.
- Keep background only where the intended reader would otherwise fail to follow the next sentence.
- Prefer the concrete action or object over a label for it: "we have to run PO2.0 on every pair," not "the method has a scaling challenge."
- When the work is unfinished, say exactly what is unknown. Do not replace uncertainty with a polished research-programme ending.
- Check every number and expected scaling against the source. Preserve placeholders and rough estimates as rough estimates.
- Delete any final sentence whose only function is to make the piece sound finished.

As a final test, ask what could be deleted without preventing the reader from following the thought. Delete it. If the result now sounds abrupt but complete, that is usually closer to the corpus than adding fluent scaffolding.

### The central principle: carry the reader's state forward

Treat a paragraph as a sequence of changes in what the reader understands. A sentence should begin from a fact, distinction, uncertainty, or question that is already active, then add the next thing needed. The next sentence should use that new state.

This is more important than making every sentence independently elegant. Repeating a concrete noun can be better than replacing it with a vague “this.” A short connective sentence can be necessary if it lets the reader see why the next fact appears. Conversely, delete a fluent sentence if it merely sounds like the sort of sentence that belongs in scientific prose.

Before drafting, identify:

1. What exactly must this passage make the reader understand?
2. What does the reader already know at its beginning?
3. Which facts, in which order, make the point follow?
4. Where should the passage stop?

Do not replace this chain with a generic pattern of topic sentence, caveat, and conclusion.

### Paragraphs are units of reasoning

Give each paragraph one job. Common jobs are: establish the physical setup; expose an obstacle; explain a mechanism; compare two approaches; state a result; narrow a conclusion. A paragraph may end on a limitation or a condition. It does not need a final sentence that announces its importance.

Start the next paragraph when the argument changes jobs. Do not force distinct ideas into one paragraph merely because they concern the same broad topic. Equally, do not create a new paragraph just to repeat the thesis in a more general form.

The order of explanation matters. When a method is useful because other methods have a limitation, explain the relevant limitation first. When a caveat changes the interpretation of a result, put it near that result. The reader should not have to hold an unmotivated fact in memory while waiting to learn why it was mentioned.

### Sentences and phrasing

Write plainly, with a mix of short direct sentences and longer sentences that carry one connected train of thought. Use the ordinary word unless technical precision requires a specialist one.

Most sentences should be built from an identifiable subject and an ordinary verb: an event *has* a posterior, a cost *grows*, two distributions *overlap*, a search *finds* a pair, or “we *simulate* the background.” Prefer these to noun-heavy substitutes such as “the characterization of,” “the implementation of,” “the utilization of,” or “the facilitation of.” Do not search for synonyms after a technical noun has been chosen. The recurrence of “pair,” “background,” or “posterior” is usually less distracting than a sequence of “candidate association,” “null distribution,” and “inference object.”

Do not make every relation rhetorically sharp. A colon, an em dash, a semicolon, or a prepared contrast can make an ordinary continuation sound written for effect. Use a full stop, “but,” “because,” or “so” unless the stronger punctuation represents the thought more accurately. Avoid em dashes in new prose. In formal writing, contractions are uncommon; in messages and internal notes they are natural.

- Name what acts, changes, or is compared. Do not hide the subject in abstractions such as “the analysis,” “the framework,” or “the approach” when a concrete object, person, measurement, or calculation is available.
- Make causal relations visible. Use “because,” “therefore,” “if,” “as,” or a repeated concrete noun when they describe the actual relation. Do not use transitions just to smooth the surface.
- Keep qualifications next to the claim they qualify. A limitation is useful when it changes what the claim means, not when it performs caution.
- Prefer literal phrasing. Explain what a material, signal, calculation, or person does. Do not turn an ordinary idea into a slogan, a metaphor, or a memorable contrast.
- Use lists only when the items do separate work. Do not collect three examples or three benefits merely to make the prose look complete.
- Use active first person for the work being described: “we find,” “we model,” “we restrict,” “I will test.” Use passive or impersonal phrasing when the actor is irrelevant or when the mechanism deserves emphasis. Do not mechanically make an abstraction the actor.
- Preserve the local context. If GW, SNR, a parameter, or a notation has already been defined, keep using it in the established form. Do not re-expand an acronym or rename a quantity without reason.

The target prose can be direct without being blunt. It may say “This is because…” or “One complication is…” when that is the shortest honest way to continue the thought. It does not need decorative transitions.

### Scientific explanation and claims

Introduce enough physical intuition to make the formal point intelligible. Then add formalism, a number, or a method when it does real explanatory work. Equations and quantities belong inside the argument: state what they are for, then explain what follows from them.

Distinguish carefully among what is observed, calculated, forecast, interpreted, and proposed. Write the difference into the verb:

- “we find” or “the data show” for a result;
- “this implies” for a consequence;
- “we forecast” or “is likely under these assumptions” for a forecast;
- “may,” “could,” or “we plan to” for an extension.

Motivate through the concrete obstacle or opportunity. Explain why a computation, measurement, or limitation matters by showing its consequence. Do not announce that it is important, timely, transformative, central, or exciting.

Be exact about scope. A non-detection is not absence. A validated internal test is not validation of the physical model. A forecast is not an outcome. Do not make a claim broader merely because the narrower one already sounds useful.

### What makes prose sound wrong

The main failure mode is not bad grammar. It is prose that has been assembled from familiar scientific moves rather than written from the argument at hand. It often has one or more of these properties:

- It announces a reframing, difficulty, controversy, or conclusion instead of stating the relevant fact.
- It introduces a contrast that the preceding discussion did not require.
- It moves to a nearby true topic rather than continuing the current line of thought.
- It replaces a causal explanation with a broad label such as “more effective,” “robust,” “meaningful,” or “evidence-based.”
- It finishes every paragraph by enlarging the consequence, then finishes the piece by repeating all of them.
- It makes the reader into an imagined decision-maker when the task is to explain the subject itself.

Avoid generic grant language, sales language, and prepared-sounding binary constructions. Do not use phrases such as “not only … but also,” “the key question is,” “the useful question is narrower,” “this is not merely,” “at the heart of,” “offers a route,” or “neither X nor Y” as substitutes for reasoning. The problem is not the words themselves; it is that they often stand where a real connective thought should be.

### Genre and register

The corpus contains papers, proposals, outreach material, emails, and informal technical messages. Directness is stable across them, but the amount of setup and the degree of polish are not. Do not force the abruptness of an internal message onto a paper introduction, or the completeness of a paper introduction onto an answer to a colleague.

For a technical paper, conventional setup and signposting are allowed when the reader needs them. Keep the prose continuous. Explain the scientific reason a method, figure, or result matters. Discuss earlier work by its role in the present argument, not as a display of coverage. “However,” “Thus,” and “In this paper, we…” are not forbidden; they are wrong only when they announce a relation the sentences have not established.

For a research statement or proposal, connect past work, the remaining obstacle, and planned work into one programme. State what is proposed as proposed. Show feasibility through a concrete method and test, not through confidence language.

For an email or internal note, state the object, decision, request, or result early. Give only the context needed to act. Be candid about what is uncertain or unfinished. It is acceptable to say “I don't like this figure,” “I haven't calculated this exactly,” or “I don't have a clear mechanism yet.” Do not translate those sentences into impersonal professional language.

For public-facing writing, begin from a familiar physical observation if it helps. Keep the causal explanation intact. Do not substitute enthusiasm for explanation. The amount of explanation depends on the artifact: a poster may need the full visible chain, while a casual answer may need only two sentences. Do not turn every general-reader prompt into a poster.

### Revision protocol

Read the draft once for argument before editing words.

1. Write a short label for the job of each paragraph. Split, merge, or reorder until the labels form the intended argument.
2. For every sentence, ask: what does it use from the preceding text, and what does it make possible next? If the answer to both is “nothing,” remove or rewrite it.
3. Check every contrast, caveat, and transition. It must answer a need created earlier, not a need created by generic prose habits.
4. Check local nouns, acronyms, quantities, and pronouns. The reader should always know what a sentence refers to.
5. Remove the final summary unless it adds a genuinely new consequence. Stop once the requested point has been made.

The objective is not elegant prose in the abstract. It is prose in which the reader can follow a real person thinking through the subject, without being pushed by a visible writing template.

### Corpus-derived refinements: make the argument concrete before making it general

The supplied papers, proposal, poster, and emails show a consistent working habit that the rules above should preserve. The writer usually begins with the object or mechanism at issue, then states the exact problem it creates, then says what is calculated, tested, or proposed. General significance comes after that chain, if it is needed at all.

For example, do not begin a technical paragraph with an evaluative summary such as “NPE changes the inference workflow” or “validation is central.” Begin with the operation: the usual calculation evaluates a likelihood repeatedly; an amortized estimator is trained on simulations and is then evaluated for new data. The reason validation is needed follows from the simulations and the approximation. The reader should not have to supply this chain.

#### The usual order of a technical argument

Use the following order when it matches the material:

1. State the physical setup, data object, or calculation in ordinary but precise terms.
2. State the specific obstacle, ambiguity, or limit it creates.
3. Give the method as a response to that obstacle, including the part of the method that matters.
4. State the result with its scope, numerical scale, or condition.
5. Put the caveat beside the result if it changes how the result should be used.

This is not a mandatory five-sentence template. It is a test of motivation. A method should arrive because the preceding text made it necessary. A result should be followed by the consequence that the result actually establishes, not by a generic claim of relevance.

The papers often make a broad scientific opportunity concrete before turning to the analysis. For example: lensing produces multiple copies with specified differences; identifying them means distinguishing those copies from accidentally similar independent events; the false-alarm background is therefore the practical problem. Keep that level of causal continuity. Do not replace it with “this presents a challenge” or “the key question is.”

#### Local evidence, scope, and voice

- Prefer a result stated in the form “we find X under Y” over a polished verdict about X. Use a number, a scale, an assumption, or a comparison whenever one is available and useful.
- State why a conclusion is limited in the same local context: “this bound should be treated as an upper bound because …”; “the approximation is expected to hold when …”; “the remaining discrepancy is likely numerical because …”. Do not append a ceremonial caveat after the argument has moved on.
- It is acceptable to show an unresolved step honestly: “This was puzzling,” “we believe,” “we note,” “may be,” and “we leave this for future work” all occur naturally when they specify what is known and what is not. Do not stack hedges merely to sound cautious.
- Use first person to describe an actual action or inference: “we simulate,” “we compare,” “we find,” “I propose.” Do not use “we” to make a broad claim that has no visible calculation, observation, or decision behind it.
- When comparing approaches, name the missing factor, calculation, or assumption. “Faster but less accurate” is usually too abstract; explain what information is discarded, what cost is avoided, or which failure appears.

#### Diction and sentence movement

The target prose is plainer and more direct than generic polished scientific prose. It tolerates repeated nouns because repetition maintains the argument. It also uses small connective sentences such as “This has the drawback that …”, “One complication is …”, “To overcome this, …”, and “In light of this, …” when they state a real relation.

- Keep a technical noun stable after defining it. If the paragraph is about the background distribution, keep saying “background distribution”; do not rotate through “landscape,” “setting,” “framework,” or “inference environment.”
- Use a long sentence only when its clauses describe one connected mechanism. Otherwise split it, particularly when moving from a physical fact to an inference or a computational consequence.
- The prose can be candid and mildly conversational in the right register: “This was puzzling,” “it is easy to see,” or “we can still recover …”. Preserve that directness when it explains rather than performs informality.
- Avoid stock literary-critical or grant-style abstractions unless the next sentence cashes them out. Phrases such as “moral imagination,” “its durability,” “a valuable route,” “changes the workflow,” “central to,” “the key takeaway,” and “ultimately” are often conclusions in place of reasoning.

#### Public-facing and professional prose

For public explanation, begin with the familiar observation and unpack the mechanism in visible steps. The chirp-bottle material does not ask the reader to admire an analogy; it explains the air-column height, wavelength, and frequency before relating that change to an inspiralling binary. Keep the scientific connection explicit and state the practical imperfection plainly.

For emails and professional prose, lead with the action, decision, or question. Then provide only the technical detail needed to let the recipient respond. The tone can state disagreement directly: identify what has been done, what has not been done, and why that changes the proposed claim. Avoid softening a substantive limit into empty politeness.

#### Diagnostic questions for an LLM draft

Before accepting a paragraph, ask:

1. What concrete object, calculation, or observation is this paragraph about? Is it named in the first two sentences?
2. What exact difficulty or inference follows from it? Could a reader identify it without translating a broad label such as “challenge” or “importance”?
3. Does the method appear only after the text has explained why it is required?
4. Which claim in the paragraph is observed, calculated, proposed, or merely interpreted? Does the verb make that distinction visible?
5. Could the final sentence be removed because it only says the previous sentences matter? If so, remove it.

#### Calibration: common failure modes in generated prose

An essay can be grammatically clean and still miss the target voice. The following patterns require revision:

- **Thesis before evidence:** “Pratchett’s work endures because …” or “NPE changes inference because …” announces a conclusion before the reader has seen the relevant mechanism or example. Start with the text, data, or calculation instead.
- **Character or method as a slogan:** “Weatherwax represents responsibility” and “NPE moves the cost” compress the point too early. Describe what the character does, or which cost is moved from which calculation to which training stage, before interpreting it.
- **A list that impersonates an argument:** several applications, parameters, or validation tests do not explain why one leads to the next. Retain the items only when each advances the same causal chain.
- **Polished closing moral:** do not end by saying that a work “endures,” a method “provides a route,” or a result “matters.” End on the narrowed conclusion, limitation, next calculation, or concrete consequence already established.

#### What the working voice sounds like

The corpus spans papers, proposals, outreach, and correspondence. The correspondence and rough notes make one feature especially easy to see: the writing has a person in it. The writer says what they have done, what has gone wrong, what they have not calculated, and what they need from someone else. Preserve that ownership at the level allowed by the genre. Do not reproduce typos or fragments mechanically, but do keep the directness that makes them possible.

Start from the live problem, not from the subject area. “We have to run PO2.0 on every pair” is a stronger beginning than “Strong-lensing searches face a computational challenge.” “I do not like this figure because there is little to learn from it” is stronger than “The figure has limited interpretability.” A reader should be able to tell why the writer is raising the point now.

Do not turn a short explanation into a complete mini-lesson. The corpus usually chooses one mechanism that the next decision depends on, follows it to its practical consequence, and stops. It does not add a second, parallel mechanism just to sound comprehensive. In particular, do not use the reliable school-explanation sequence—definition, mechanism, qualification, application, summary—unless the prompt genuinely requires each part.

Paragraph shape should be uneven because the thought is uneven. A two-sentence paragraph may set up a fact; the next paragraph may carry the calculation and its complication. Do not give every paragraph the same three-to-five-sentence length, a transition at the start, and a neat takeaway at the end. End where the writer reaches the unresolved choice, the request, the limitation, or the useful fact. Do not manufacture a final moral.

For an unfamiliar, everyday subject, write as if explaining the one surprising detail that prompted the question, not as if writing a textbook box. A fan removes the humid air next to a wet shirt; that is enough if it answers the question. Do not automatically add a molecular accounting, a humidity exception, an analogy, and a concluding principle. Add another factor only if the reader needs it to understand the point being made.

For work in progress, expose the incompleteness plainly and specifically. “I do not yet know how to choose the boxes” is better than “The optimal configuration remains an open question.” “AI might help, but I do not have a clear mechanism yet” is acceptable when that is the truth. A proposal should sound like the next thing to try, not like a completed research programme.

#### Revision test: remove the fluent scaffolding

After drafting, mark and normally remove these sentences or clauses unless they carry a fact that the next sentence uses:

- A broad opening definition of the topic.
- A sentence that announces the paragraph’s point (“The practical problem is therefore …”, “This is why …”, “This illustrates …”).
- A parallel example added only to make the explanation feel complete.
- A final sentence that repeats that the mechanism is useful, important, or relevant.

Then read the remaining passage aloud. It should sound like someone explaining their own calculation or decision to a real colleague: particular nouns recur, confidence varies with the evidence, and one detail may get much more space than the others because it is the detail that matters here.

#### Final factual-chain check

Read every causal sequence literally before editing for elegance. Check the direction of a change, the sign of an effect, and the order of the mechanism: which quantity rises or falls, which gap opens or closes, what happens first, and which component is acted on. A fluent sentence with one reversed physical relation is worse than a plain sentence with the whole mechanism visible. If a claim depends on a numerical threshold, a model assumption, or a local condition, name it rather than relying on an intuitive but untested shorthand.

#### Priority calibration: write from the working stance

This section takes priority if the earlier advice could be read as a recipe for a well-made explanatory article. The corpus does not sound like a retrospective explanation prepared after all the reasoning is finished. It sounds like the writer is already inside the problem and is telling a colleague what they see.

For a research idea, draft the note in that stance. Start with the part that is currently annoying, expensive, missing, or hard to interpret. Then write the proposed move in the plain conditional language that a person would use while thinking it through: “how about …”, “in the simplest version …”, “this may be enough for an initial test.” A polished internal note can clean up those phrases, but must retain their function: the reader sees the author’s current reasoning, rather than a completed method being presented in five numbered conceptual stages.

Do not add the usual explanatory furniture around that live thought:

- Do not restate the full scientific context if the intended reader already has it.
- Do not give the existing method, the bottleneck, the proposal, the correction, and the limitation one balanced paragraph each. Combine or separate them according to which thought actually needs space.
- Do not turn an unresolved implementation choice into a conventional research conclusion. Leave it as the next experiment, a concrete uncertainty, or an ordinary question.

For a general-reader answer, lead with the direct answer in the first sentence and use the next sentence only to make that answer intelligible. Do not automatically add a contrast (“it is not …”), a practical remedy, or a final restatement. If a reader asked why an apple browns, the sentence about the cut surface meeting oxygen is sufficient unless the prompt also asks how to prevent browning. Short is often more faithful than a complete answer.

At sentence level, prefer the words a technically minded person would say while pointing at the relevant object: “the pairs that happen to overlap,” “the part of the background we need,” “the box is too loose,” “I have not worked out how to choose this yet.” Replace elevated but accurate substitutes such as “relevant parts of parameter space,” “concentrated near,” “recover the distribution,” and “the optimal configuration remains” unless their extra precision is necessary. The aim is not informality; it is to make the writer’s own object, action, and uncertainty visible.

One final check for generated polish: remove connective labels that describe the structure of the explanation instead of continuing the thought. “There is an obvious limit …”, “In the first instance …”, and “If this works …” are often the model arranging its answer for the reader. Prefer the actual next claim: “We can train the network in the other direction.” “The mass-sheet degeneracy means it will not identify one unique lens.” A plain “the idea is” or “the problem is” can be natural when it points to a concrete thought; keep it if a real colleague would use it at that turn.

For a short everyday answer, resist the last layer of correct scientific explanation. “Metal carries heat away from your hand faster than wood, so your hand cools faster” usually answers the question. A sentence about skin nerves, thermal diffusivity, or a practical comparison belongs only if the prompt creates a need for it. The target is a person answering this question now, not a flawless reference entry.
