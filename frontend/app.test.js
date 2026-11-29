const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

class FakeElement {
  constructor(tagName = "div") {
    this.tagName = tagName.toUpperCase();
    this.children = [];
    this.attributes = {};
    this.dataset = {};
    this.hidden = false;
    this.value = "A sufficiently long legal question";
    this.open = false;
  }

  addEventListener(name, callback) { this[`on${name}`] = callback; }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = nodes; this._text = undefined; }
  setAttribute(name, value) { this.attributes[name] = value; }
  setCustomValidity() {}
  reportValidity() {}
  scrollIntoView() {}
  get childElementCount() { return this.children.filter((child) => child instanceof FakeElement).length; }
  set textContent(value) { this._text = String(value); this.children = []; }
  get textContent() {
    return this._text !== undefined
      ? this._text
      : this.children.map((child) => child.textContent || "").join("");
  }
}

function makeResponse(answer, sources, unknownIds = [], fetchImpl = null, overrides = {}) {
  const selectors = [
    "#query-form", "#query", "#query-count", "#submit-button", ".button-label",
    "#request-status", "#results", "#answer-text", "#metrics", "#sources",
    "#source-count", "#empty-sources", "#warning", "#citation-warning",
    "#disclaimer", "#result-intent", "#diagnostics",
    "#query-processing", "#query-processing-summary", "#sub-question-heading", "#sub-question-list",
  ];
  const elements = new Map(selectors.map((selector) => [selector, new FakeElement()]));
  elements.get("#submit-button").setAttribute = function (name, value) {
    this.attributes[name] = value;
  };
  const document = {
    querySelector: (selector) => elements.get(selector),
    createElement: (tag) => new FakeElement(tag),
    createTextNode: (text) => ({ textContent: String(text) }),
  };
  const response = {
    answer,
    sources,
    citation_validation: { unknown_source_ids: unknownIds },
    scores: {},
    metadata: {},
    disclaimer: "Legal disclaimer",
    ...overrides,
  };
  const context = {
    window: {}, document, URL,
    fetch: fetchImpl || (async () => ({ ok: true, json: async () => response })),
  };
  const appPath = path.join(__dirname, "app.js");
  vm.runInNewContext(fs.readFileSync(appPath, "utf8"), context);
  return { elements, submit: elements.get("#query-form").onsubmit };
}

async function render(answer, sources, unknownIds) {
  const harness = makeResponse(answer, sources, unknownIds);
  await harness.submit({ preventDefault() {} });
  return harness.elements;
}

function descendants(element, tagName) {
  return element.children.flatMap((child) => {
    if (!(child instanceof FakeElement)) return [];
    return [
      ...(child.tagName === tagName.toUpperCase() ? [child] : []),
      ...descendants(child, tagName),
    ];
  });
}

test("Markdown principle table renders as stacked sections with direct judgment links", async () => {
  const elements = await render(
    "# Anticipatory bail principles\n\n| Principle | Explanation | Source |\n| --- | --- | --- |\n| Risk of flight | The court may consider whether the accused may abscond. | Source 1 |\n| Severity of offence | The seriousness of the alleged offence may matter. | Source 2 |",
    [
      { source_id: "1", url: "https://court.example/judgment/one" },
      { source_id: "2", url: "https://court.example/judgment/two" },
    ],
  );
  const answer = elements.get("#answer-text");
  assert.equal(answer.children[0].tagName, "H2");
  assert.equal(descendants(answer, "section").length, 2);
  assert.equal(descendants(answer, "table").length, 0);
  assert.match(answer.textContent, /Risk of flight/);
  assert.match(answer.textContent, /whether the accused may abscond/);
  const links = descendants(answer, "a");
  assert.deepEqual(links.map((link) => link.href), [
    "https://court.example/judgment/one",
    "https://court.example/judgment/two",
  ]);
  assert.ok(links.every((link) => link.target === "_blank" && link.rel === "noopener noreferrer"));
});

test("live diagnostics show the original and rewritten query without claiming answer improvement", async () => {
  const harness = makeResponse(
    "An answer with no citation.",
    [],
    [],
    null,
    {
      query: "Original question about bail conditions",
      scores: { relevance: 0.52, faithfulness: 0.4 },
      metadata: {
        detected_intent: "Criminal",
        self_healed: false,
        rewrite_attempted: true,
        rewrite_succeeded: true,
        rewrite_failed: false,
        rewritten_query: "bail conditions for accused",
        retry_attempted: true,
        retry_succeeded: true,
        retry_failed: false,
        fallback_activated: false,
        initial_chunk_ids: ["chunk-initial"],
        final_chunk_ids: ["chunk-retry"],
        case_type_filter: {
          initial_status: "applied_inferred",
          initial_value: "Criminal",
          retry_status: "removed_inferred",
        },
        timings_ms: { total_pipeline_ms: 145 },
      },
    },
  );
  await harness.submit({ preventDefault() {} });
  const diagnostics = harness.elements.get("#metrics");
  assert.match(diagnostics.textContent, /Original question about bail conditions/);
  assert.match(diagnostics.textContent, /bail conditions for accused/);
  assert.match(diagnostics.textContent, /Recovery outcome/);
  assert.match(diagnostics.textContent, /Not recovered/);
  assert.match(diagnostics.textContent, /chunk-initial/);
  assert.match(diagnostics.textContent, /chunk-retry/);
  assert.doesNotMatch(diagnostics.textContent, /answer improved/i);
});

test("rewrite diagnostics distinguish unchanged, changed, rejected, provider failure, and retry outcome", async () => {
  const cases = [
    {
      rewrite: { attempted: true, provider_succeeded: true, changed: false, validation_status: "accepted", original_query: "What is bail?", rewritten_query: "What is bail?", retry_executed: true, retrieval_outcome: "completed" },
      expected: [/Succeeded/, /accepted/, /Rewritten query changed[\s\S]*No/, /Valid but unchanged/, /Retry retrieval outcome[\s\S]*completed/],
    },
    {
      rewrite: { attempted: true, provider_succeeded: true, changed: true, validation_status: "accepted", original_query: "What is the bail process?", rewritten_query: "What is bail process?", retry_executed: true, retrieval_outcome: "completed" },
      expected: [/Valid and changed/, /retrieval impact is not inferred/],
    },
    {
      rewrite: { attempted: true, provider_succeeded: true, changed: null, validation_status: "rejected", original_query: "What is bail?", rewritten_query: null, retry_executed: true, retrieval_outcome: "completed" },
      expected: [/Rewrite validation[\s\S]*rejected/, /Rejected; the original query was used for retry/],
    },
    {
      rewrite: { attempted: true, provider_succeeded: false, changed: null, validation_status: "not_run", original_query: "What is bail?", rewritten_query: null, retry_executed: true, retrieval_outcome: "failed" },
      expected: [/Rewrite provider operation[\s\S]*Failed/, /Provider failed; the original query was used for retry/, /Retry retrieval outcome[\s\S]*failed/],
    },
  ];
  for (const { rewrite, expected } of cases) {
    const harness = makeResponse("Answer", [], [], null, {
      query: rewrite.original_query,
      execution_trace: { rewrite },
    });
    await harness.submit({ preventDefault() {} });
    const text = harness.elements.get("#metrics").textContent;
    for (const matcher of expected) assert.match(text, matcher);
    assert.doesNotMatch(text, /answer improved/i);
  }
});

test("decomposition diagnostics show each sub-question with its actual intent and filters", async () => {
  const harness = makeResponse("Answer", [], [], null, {
    query: "Compound original question?",
    execution_trace: {
      decomposition: {
        triggered: true,
        status: "success",
        original_query: "Compound original question?",
        sub_questions: ["What is bail?", "How are conditions set?"],
        duration_ms: 12.5,
      },
      retrieval_units: [
        { query: "What is bail?", detected_intent: "Criminal", case_type_filter: "Criminal", filters: {} },
        { query: "How are conditions set?", detected_intent: "Civil", case_type_filter: "Civil", filters: { court_type: "HC" } },
      ],
    },
  });
  await harness.submit({ preventDefault() {} });
  const section = harness.elements.get("#query-processing");
  assert.equal(section.hidden, false);
  const visibleText = harness.elements.get("#query-processing-summary").textContent
    + harness.elements.get("#sub-question-list").textContent;
  assert.match(visibleText, /Compound original question/);
  assert.match(visibleText, /Decomposition completed/);
  assert.match(visibleText, /12\.5 ms/);
  assert.match(visibleText, /What is bail\?/);
  assert.match(visibleText, /How are conditions set\?/);
  assert.match(visibleText, /Criminal/);
  assert.match(visibleText, /court type filter/);
  assert.match(visibleText, /HC/);
});

test("normal query diagnostics report decomposition as not applicable and show its retrieval unit", async () => {
  const harness = makeResponse("Answer", [], [], null, {
    execution_trace: {
      decomposition: {
        triggered: false, status: "not_applicable", original_query: "What is bail?",
        sub_questions: [], fallback_reason: null, duration_ms: null,
      },
      retrieval_units: [{
        query: "What is bail?", detected_intent: "Criminal",
        case_type_filter: "Criminal", filters: {},
      }],
    },
  });
  await harness.submit({ preventDefault() {} });
  assert.match(harness.elements.get("#query-processing-summary").textContent, /Not applicable \(single query\)/);
  assert.match(harness.elements.get("#sub-question-list").textContent, /What is bail\?/);
  assert.match(harness.elements.get("#sub-question-list").textContent, /Criminal/);
});

test("decomposition fallback explains that the original query was used", async () => {
  const harness = makeResponse("Answer", [], [], null, {
    execution_trace: {
      decomposition: {
        triggered: true, status: "fallback", original_query: "What is bail and how?",
        sub_questions: [], fallback_reason: "Decomposition failed (TimeoutError).", duration_ms: 25,
      },
      retrieval_units: [{
        query: "What is bail and how?", detected_intent: "Criminal",
        case_type_filter: "Criminal", filters: {},
      }],
    },
  });
  await harness.submit({ preventDefault() {} });
  assert.match(harness.elements.get("#query-processing-summary").textContent, /original query used/);
  assert.match(harness.elements.get("#query-processing-summary").textContent, /TimeoutError/);
  assert.match(harness.elements.get("#sub-question-list").textContent, /What is bail and how\?/);
});

test("single and clarify decisions are visible without inventing decomposition details", async () => {
  const single = makeResponse("Answer", [], [], null, {
    execution_trace: {
      decomposition: {
        analysis_ran: true, candidate: true, detection_signals: ["explicit_comparison"],
        detection_reason: "Comparison language detected.", decision_requested: true,
        llm_decision: "single", decision_reason: "One combined issue is sufficient.",
        validation_status: "passed", triggered: true, status: "single",
        original_query: "Compare bail and parole.", sub_questions: [], duration_ms: 8,
      },
      retrieval_units: [{ query: "Compare bail and parole.", detected_intent: "Criminal", case_type_filter: "Criminal", filters: {} }],
    },
  });
  await single.submit({ preventDefault() {} });
  const singleText = single.elements.get("#query-processing-summary").textContent;
  assert.match(singleText, /LLM decision result/);
  assert.match(singleText, /single/);
  assert.match(singleText, /Comparison language detected/);

  const clarify = makeResponse("Please clarify the legal issue.", [], [], null, {
    execution_trace: {
      decomposition: {
        analysis_ran: true, candidate: true, detection_signals: ["explicit_comparison"],
        detection_reason: "Comparison language detected.", decision_requested: true,
        llm_decision: "clarify", decision_reason: "The compared issues are unspecified.",
        validation_status: "passed", triggered: true, status: "clarify",
        original_query: "Compare these issues.", sub_questions: [], duration_ms: 9,
      },
      retrieval_units: [],
    },
  });
  await clarify.submit({ preventDefault() {} });
  const clarifyText = clarify.elements.get("#query-processing-summary").textContent;
  assert.match(clarifyText, /clarify/);
  assert.match(clarifyText, /The compared issues are unspecified/);
  assert.equal(clarify.elements.get("#sub-question-list").hidden, true);
});

test("missing optional decomposition diagnostics do not render an empty section or null values", async () => {
  const withoutTrace = await render("Answer", [], []);
  assert.equal(withoutTrace.get("#query-processing").hidden, true);
  const incomplete = makeResponse("Answer", [], [], null, { execution_trace: { decomposition: {} } });
  await incomplete.submit({ preventDefault() {} });
  assert.equal(incomplete.elements.get("#query-processing").hidden, true);
  assert.doesNotMatch(incomplete.elements.get("#metrics").textContent, /undefined|null/);
});

test("bold category table and separator row render as labeled stacked content", async () => {
  const elements = await render(
    "Penalty categories\n\n| **Category** | **Minimum Sentence** | **Maximum Sentence** | **Additional Penalties** | **Source** |\n\n| :--- | ---: | :---: | :--- | --- |\n| **Category A** | At least three years | Up to ten years | Fine and forfeiture | Source 1 |\n| **Category B** | Five years | Life imprisonment | Fine [Source 2] | Source 2 |",
    [
      { source_id: "1", url: "https://court.example/category-a" },
      { source_id: "2", url: "https://court.example/category-b" },
    ],
  );
  const answer = elements.get("#answer-text");
  assert.equal(descendants(answer, "section").length, 2);
  assert.equal(descendants(answer, "table").length, 0);
  assert.doesNotMatch(answer.textContent, /\|\s*:?-{3,}/);
  assert.match(answer.textContent, /Minimum Sentence: At least three years/);
  assert.match(answer.textContent, /Maximum Sentence: Up to ten years/);
  assert.match(answer.textContent, /Additional Penalties: Fine and forfeiture/);
  assert.equal(descendants(answer, "strong").some((node) => node.textContent === "Category A"), true);
  assert.deepEqual(descendants(answer, "a").map((link) => link.href), [
    "https://court.example/category-a",
    "https://court.example/category-b",
    "https://court.example/category-b",
  ]);
});

test("existing headings and paragraphs stay ordinary answer content", async () => {
  const elements = await render(
    "## Answer title\n\nThe court considered the available evidence Source 1, Section 13.\n\nFurther explanation remains a paragraph.",
    [{ source_id: "1", url: "https://court.example/judgment/one" }],
  );
  const answer = elements.get("#answer-text");
  assert.equal(answer.children[0].tagName, "H3");
  assert.equal(descendants(answer, "section").length, 0);
  assert.equal(descendants(answer, "p").length, 2);
  assert.equal(descendants(answer, "a")[0].href, "https://court.example/judgment/one");
  assert.match(answer.textContent, /Section 13/);
});

test("plain source references link without consuming associated statutory provisions", async () => {
  const elements = await render(
    "Source 1, Section 376(1); Source 1, Section 376(2)(f) & (g). Sources 1 and 3.",
    [
      { source_id: "1", url: "https://court.example/one" },
      { source_id: "3", url: "https://court.example/three" },
    ],
  );
  const answer = elements.get("#answer-text");
  const links = descendants(answer, "a");
  assert.deepEqual(links.map((link) => link.href), [
    "https://court.example/one",
    "https://court.example/one",
    "https://court.example/one",
    "https://court.example/three",
  ]);
  assert.match(answer.textContent, /Section 376\(1\)/);
  assert.match(answer.textContent, /Section 376\(2\)\(f\) & \(g\)/);
  assert.match(answer.textContent, /Source 1 .* and Source 3/);
});

test("multiple source IDs resolve independently to their judgment URLs", async () => {
  const elements = await render(
    "| Principle | Explanation | Sources |\n| --- | --- | --- |\n| Procedure | More than one judgment is relevant. | Source 1, Source 2 |",
    [
      { source_id: "1", url: "https://court.example/one" },
      { source_id: "2", url: "https://court.example/two" },
    ],
  );
  assert.deepEqual(descendants(elements.get("#answer-text"), "a").map((link) => link.href), [
    "https://court.example/one",
    "https://court.example/two",
  ]);
});

test("unknown and linkless references are not fabricated or linked", async () => {
  const elements = await render(
    "| Principle | Explanation | Source |\n| --- | --- | --- |\n| Evidence | Explanation Source 9. | Source 1, Source 9 |",
    [{ source_id: "1", url: "javascript:alert(1)" }],
  );
  const answer = elements.get("#answer-text");
  assert.equal(descendants(answer, "a").length, 0);
  assert.match(answer.textContent, /original link unavailable/);
  assert.match(answer.textContent, /Source 9/);
  assert.equal(elements.get("#citation-warning").hidden, false);
  assert.match(elements.get("#citation-warning").textContent, /\[Source 9\]/);
});

test("answer without inline source references keeps ordinary text unlinked", async () => {
  const elements = await render(
    "The answer contains no source references or citations.",
    [{ source_id: "1", url: "https://court.example/one" }],
  );
  assert.equal(descendants(elements.get("#answer-text"), "a").length, 0);
  assert.equal(elements.get("#citation-warning").hidden, true);
});

test("long explanations are preserved and responsive principle styles remain defined", async () => {
  const longText = "Legal explanation ".repeat(300).trimEnd();
  const elements = await render(
    `| Principle | Explanation | Source |\n| --- | --- | --- |\n| Long explanation | ${longText} | Source 1 |`,
    [{ source_id: "1", url: "https://court.example/one" }],
  );
  assert.ok(elements.get("#answer-text").textContent.includes(longText));
  const styles = fs.readFileSync(path.join(__dirname, "styles.css"), "utf8");
  assert.match(styles, /\.principle-section\s*\{/);
  assert.match(styles, /@media\s*\(max-width:\s*560px\)/);
});
