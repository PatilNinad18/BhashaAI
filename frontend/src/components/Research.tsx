import { ArrowRight, BookOpen, CircleAlert, GitBranch, Layers3, LibraryBig } from 'lucide-react'

const results = [
  { name: 'Custom Translate', cases: 30, bleu: 24.8360, chrf: 51.2181, route: 'IndicTrans2' },
  { name: 'Custom Simplify', cases: 30, bleu: 8.4395, chrf: 35.4135, route: 'Experimental B' },
  { name: 'Custom Explain', cases: 30, bleu: 5.4394, chrf: 30.8213, route: 'Experimental B' },
  { name: 'IN22-Gen', cases: 1024, bleu: 30.3810, chrf: 55.4952, route: 'IndicTrans2' },
  { name: 'IN22-Conv', cases: 1503, bleu: 15.9509, chrf: 47.1391, route: 'IndicTrans2' },
]

export function Research() {
  return <div className="research-page page-shell">
    <header className="page-heading"><div><p className="eyebrow"><LibraryBig size={14} /> Phase 5B · verified evaluation</p><h1>Research &amp; evaluation</h1><p className="page-description">Measured results, training methodology and limitations of the frozen research architecture.</p></div></header>
    <div className="research-kpis">
      <div className="kpi"><span>Final predictions</span><strong>2,617</strong><p>90 custom and 2,527 IN22</p></div>
      <div className="kpi"><span>Trainable adapter parameters</span><strong>17,432,576</strong><p>Qwen3-1.7B · QLoRA</p></div>
      <div className="kpi"><span>Validation loss reduction</span><strong>53.77<span>%</span></strong><p>1.33312 → 0.61626 · best step 300</p></div>
    </div>
    <section className="research-section"><div className="section-heading"><div><p className="eyebrow"><BookOpen size={14} /> Final held-out and external evaluation</p><h2>Translation and task scores</h2></div><span className="subtle-tag">SacreBLEU 2.6.0</span></div>
      <div className="table-scroll" role="region" aria-label="Evaluation scores" tabIndex={0}>
        <table className="metrics-table" aria-label="Final held-out and external evaluation">
          <thead><tr><th scope="col">Evaluation</th><th scope="col">Cases</th><th scope="col">BLEU</th><th scope="col">chrF++</th></tr></thead>
          <tbody>{results.map(row => <tr key={row.name}>
            <th scope="row"><strong>{row.name}</strong><small>{row.route}</small></th>
            <td>{row.cases.toLocaleString('en-US')}</td><td>{row.bleu.toFixed(4)}</td>
            <td><div className="score-cell"><span>{row.chrf.toFixed(4)}</span><span className="score-track" aria-hidden="true"><span style={{ width: `${row.chrf}%` }} /></span></div></td>
          </tr>)}</tbody>
        </table>
      </div>
      <p className="section-note">BLEU and chrF++ quantify reference overlap on distinct tasks and datasets. Validation loss measures reference likelihood during teacher-forced evaluation. These metrics do not represent an accuracy percentage or verify semantic correctness.</p>
    </section>
    <section className="research-section"><div className="section-heading"><div><p className="eyebrow"><GitBranch size={14} /> Frozen model routing</p><h2>Two engines, one local pipeline</h2></div></div>
      <div className="routing-diagram"><div className="route-step"><span>01 · Translate</span><h3>IndicTrans2-200M</h3><p>FP16 · English to Hindi</p></div><ArrowRight className="route-arrow" size={22} /><div className="route-step"><span>02 · Experimental opt-in</span><h3>Qwen3-1.7B</h3><p>NF4 / BF16 · step 300 adapter</p></div></div>
      <p className="section-note">Translate uses IndicTrans2 directly. Experimental Simplify and Explain use the English source and its verified Hindi machine translation as separate prompt fields. The engines occupy GPU memory sequentially.</p>
    </section>
    <div className="research-columns"><section className="research-section"><div className="section-heading"><div><p className="eyebrow"><Layers3 size={14} /> QLoRA methodology</p><h2>Training and memory</h2></div></div><p>Supervised fine-tuning used the pinned Qwen tokenizer, assistant-only loss masking, 2,500 training examples, 250 validation references and two epochs (626 committed optimizer steps). The step-300 adapter was selected by validation loss and reloaded successfully.</p>
      <dl className="research-facts"><div><dt>Training quantization</dt><dd>4-bit NF4, BF16 compute</dd></div><div><dt>Peak training VRAM</dt><dd>3.37 GiB allocated / 3.66 reserved</dd></div><div><dt>IndicTrans2 custom generation peak</dt><dd>0.455 GiB allocated</dd></div><div><dt>B Qwen stage peak</dt><dd>1.442 GiB allocated / 2.289 reserved</dd></div><div><dt>Highest final generation reservation</dt><dd>2.322 GiB · IN22-Gen</dd></div></dl>
      <p className="section-note">Measured on the RTX 4050 Laptop GPU. Per-stage generation metrics exclude model loading and handoff.</p></section>
      <section className="research-section limitations-section"><div className="section-heading"><div><p className="eyebrow"><CircleAlert size={14} /> Research limitations</p><h2>Semantic acceptance failed</h2></div></div><p>The strict development gate withheld candidate selection after three critical regressions. B had 26 serious errors across 70 development cases, compared with 7 in the cached translation comparator.</p><ul><li>535 statistical audit decisions remain deferred.</li><li>Amounts, dates, permissions, conditions and instructions can change.</li><li>78 final outputs reached the token limit, including 77 external punctuation tails.</li><li>Experimental responses require explicit opt-in and source verification.</li></ul><p className="section-note">Local research use only. Human semantic verification and production certification remain outstanding.</p></section></div>
    <footer className="source-note">Sources: project reports <code>phase4_training_results.md</code>, <code>phase5_final_development_results.md</code>, <code>phase5_final_evaluation_results.md</code> and <code>phase5_model_routing.md</code>.</footer>
  </div>
}
