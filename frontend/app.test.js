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
    "#evaluation-form", "#evaluation-type", "#evaluation-split", "#load-evaluation",
    "#evaluation-status", "#evaluation-report", "#evaluation-report-title",
    "#evaluation-updated", "#evaluation-caveat", "#evaluation-summary",
    "#evaluation-judge-summary", "#evaluation-questions",
  ];
  const elements = new Map(selectors.map((selector) => [selector, new FakeElement()]));
  elements.get("#evaluation-type").value = "retrieval";
  elements.get("#evaluation-split").value = "development";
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

test("evaluation report view distinguishes unavailable from zero and shows judged coverage and per-query ranks", async () => {
  const report = {
    evaluation: "retrieval_only",
    split: "development",
    summary: {
      selected_question_count: 2,
      answerable_question_count: 2,
      insufficient_evidence_question_count: 0,
      clarification_question_count: 0,
      retrieval_error_count: 0,
      metrics: {
        precision_at_5: null,
        precision_at_5_judged_only: 0,
        recall_at_5_judged_pool: 0,
        mrr_at_5: null,
        ndcg_at_5_judged_pool: null,
        hit_rate_at_5: null,
      },
      metric_sample_counts: {
        precision_at_5: 0,
        precision_at_5_judged_only: 1,
        recall_at_5_judged_pool: 2,
        mrr_at_5: 0,
        ndcg_at_5_judged_pool: 0,
        hit_rate_at_5: 0,
      },
    },
    results: [{
      question_id: "C01",
      question: "Question with an unjudged top result",
      answerability: "answerable_from_corpus",
      retrieval_latency_ms: 25,
      qrel_count: 1,
      metrics: {
        precision_at_5: null,
        precision_at_5_status: "unavailable: returned chunks are unjudged",
        precision_at_5_judged_only: 0,
        recall_at_5_judged_pool: 0,
        mrr_at_5: null,
        mrr_at_5_status: "unavailable: unjudged result precedes known relevant result",
        ndcg_at_5_judged_pool: null,
        ndcg_at_5_status: "unavailable: returned chunks are unjudged",
        hit_rate_at_5: null,
        hit_rate_at_5_status: "unavailable: unjudged results remain unknown",
        judged_coverage_at_5: 0,
      },
      retrieved_ranking: [
        { rank: 1, chunk_id: "chunk-unjudged", judgment_status: "unjudged", relevance_grade: null },
        { rank: 2, chunk_id: "chunk-target", judgment_status: "judged", relevance_grade: 3 },
      ],
    }],
  };
  let requestedUrl = "";
  const harness = makeResponse("", [], [], async (url) => {
    requestedUrl = url;
    return { ok: true, json: async () => ({
      evaluation_type: "retrieval",
      split: "development",
      artifact_modified_at: "2026-01-01T00:00:00+00:00",
      report,
    }) };
  });
  await harness.elements.get("#evaluation-form").onsubmit({ preventDefault() {} });
  const summary = harness.elements.get("#evaluation-summary");
  assert.match(requestedUrl, /\/evaluation\/reports\/retrieval\/development$/);
  assert.match(summary.textContent, /Unavailable/);
  assert.match(summary.textContent, /0\.000/);
  assert.match(summary.textContent, /Mean judged coverage@5/);
  const rows = harness.elements.get("#evaluation-questions");
  assert.match(rows.textContent, /chunk-unjudged/);
  assert.match(rows.textContent, /grade 3/);
  assert.match(rows.textContent, /unjudged/);
});

test("answer report renders only available LLM judge dimensions and preserves failure reason", async () => {
  const report = {
    summary: {
      selected_question_count: 1,
      answerable: { metrics: { correctness: null }, metric_sample_counts: { correctness: 0 } },
      generation_failure_count: 0,
      annotation_reviewed_count: 0,
    },
    judge: {
      enabled: true,
      score_label: "Automated estimates only.",
      aggregate_all_selected: {
        answer_relevance: { mean: 3, successful_count: 1, failed_count: 0, unavailable_count: 0 },
        correctness: { mean: null, successful_count: 0, failed_count: 1, unavailable_count: 0 },
      },
    },
    results: [{
      question_id: "C02",
      question: "An answer evaluation question",
      answerability: "answerable_from_corpus",
      annotation_review_status: "unreviewed",
      answer_status: "completed",
      rag_query_latency_ms: 120,
      answer: "A generated answer.",
      metrics: { correctness: { value: null, status: "unavailable", reason: "No human-reviewed annotation." } },
      judge_status: "failed",
      judge_failure_reason: "Judge response could not be validated.",
      judge_scores: { answer_relevance: null, correctness: null },
    }],
  };
  const harness = makeResponse("", [], [], async () => ({ ok: true, json: async () => ({
    evaluation_type: "answer",
    split: "development",
    report,
  }) }));
  harness.elements.get("#evaluation-type").value = "answer";
  await harness.elements.get("#evaluation-form").onsubmit({ preventDefault() {} });
  assert.match(harness.elements.get("#evaluation-judge-summary").textContent, /3\.00 \/ 4/);
  assert.match(harness.elements.get("#evaluation-judge-summary").textContent, /Unavailable/);
  assert.match(harness.elements.get("#evaluation-questions").textContent, /Judge response could not be validated/);
  assert.match(harness.elements.get("#evaluation-questions").textContent, /No human-reviewed annotation/);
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
