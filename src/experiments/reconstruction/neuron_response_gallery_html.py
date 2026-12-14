"""Self-contained sortable neuron list with one selected response figure."""
from pathlib import Path

import pandas as pd


def write_gallery(cfg):
    output = Path(cfg.output)
    frame = pd.read_csv(output/'neuron_scores.csv')
    if frame.unit_id.duplicated().any():
        raise ValueError('Gallery requires unique neuron IDs')
    for path in frame.image:
        if not (output/path).is_file():
            raise FileNotFoundError(output/path)
    encoded = frame.to_json(orient='records', double_precision=12).replace('<', '\\u003c')
    html = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>December 10 · Neuron reconstruction gallery</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f7f8fa;color:#20242b;font:15px system-ui;line-height:1.5}
header{padding:22px 28px 14px;background:white;border-bottom:1px solid #dce1e8}h1{font-size:24px;margin:0 0 7px}p{margin:7px 0}
a{color:#215fa5}details{max-width:1400px;font-size:13px;color:#4c5665}summary{cursor:pointer;color:#215fa5;padding:5px 0}
.layout{display:grid;grid-template-columns:335px minmax(0,1fr);gap:16px;padding:18px}
aside,.viewer{background:white;border:1px solid #dce1e8;border-radius:8px;padding:14px;min-width:0}
aside{align-self:start;position:sticky;top:12px}label{display:block;font-size:13px;font-weight:600;margin:0 0 5px}
input,select{width:100%;padding:9px;border:1px solid #bdc7d5;border-radius:4px;background:white;color:#20242b;font:inherit;margin-bottom:12px}
#list{max-height:65vh;overflow:auto;margin-top:10px}button{font:inherit;cursor:pointer;border:1px solid #bdc7d5;border-radius:4px;background:white;padding:6px 12px;color:#20242b}
button:disabled{opacity:.4;cursor:default}.neuron{width:100%;display:block;text-align:left;margin:0 0 5px;padding:8px 10px;border-color:#e0e5ed}
.neuron:hover{background:#f1f6fc}.neuron[aria-pressed="true"]{background:#eaf2ff;border-color:#4e82bc}.neuron strong{font-size:14px}.neuron small{display:block;color:#566172;font-size:12px}
.toolbar{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}.toolbar h2{margin:0;font-size:20px}.navigation{display:flex;gap:6px}
#metrics{display:flex;gap:20px;flex-wrap:wrap;margin:12px 0;font-size:13px}#metrics span{display:block;color:#566172}#metrics strong{display:block;font-size:18px;color:#20242b}
#figure{display:block;width:100%;height:auto;min-height:100px}#position,#count,#metricExplanation{color:#566172;font-size:12px}.note{font-size:12px;color:#566172}.empty{padding:20px;color:#566172}
@media(max-width:850px){.layout{grid-template-columns:1fr;padding:10px}aside{position:static}#list{max-height:260px}header{padding:16px}#metrics{gap:12px}}
</style></head><body>
<header><h1>December 10 · Observed and predicted neuron responses</h1>
<p>100 ms bins · centered five-trial average within each choice/outcome · white-to-red log colors.</p>
<details><summary>How averaging, colors, and error rankings work</summary>
<p>Each neuron has four panels: left/right choice columns, reward/omission rows. Observed and predicted responses
are adjacent within each panel. Rows stay chronological. Every row averages that trial and the two neighboring
trials on each side <em>within the same condition</em>; the first and last rows use fewer trials. Counts are averaged
before applying log(1 + count) colors. Both columns share one scale across the four conditions; the scale adapts
between neurons. White is exactly zero; red indicates larger counts. No smoothing across time bins is added.</p>
<p><strong>Default ranking: relative held-out error</strong> = model squared error / squared error of that neuron's
average training response, measured only in hidden bins of the held-out trials. Lower is better; 1 matches the
reference, 0 is perfect, and values above 1 are worse. This equals 1 − R². Zero-reference cases are undefined and
listed last. It is not an estimate of the fraction of biological signal missed.</p>
<p><strong>Averaged-view MSE</strong> is the mean of (predicted − observed)² for the five-trial averaged counts shown
in the figure, before the log transform. Panel titles show this error per condition. It uses all displayed trials,
including training trials, and is a descriptive visual error rather than independent validation. It can favor
low-rate neurons. The dropdown also offers normalized native-bin held-out MSE and improvement over the average.</p>
<p>The underlying model outputs at 100 ms resolution are multiplied by each neuron's training scale and have the
trial-specific baseline restored to obtain absolute expected counts. Negative implied rates are set to zero
<em>before display averaging</em>; their frequency is shown for the selected neuron. Validation scores keep the original
unclipped outputs. They use unsmoothed individual trials, so smoothing never leaks neighboring training targets into
validation scoring. Blue marks indicate held-out center trials, but their displayed five-trial averages may contain
training neighbors. These validation trials also selected the checkpoint.</p>
<p><a href="neuron_scores.csv">Download scores for every neuron</a> · <a href="averaging_windows.csv">Averaging-window trial mapping</a></p>
</details></header>
<div class="layout"><aside>
<label for="sort">Order neurons by</label>
<select id="sort"><option value="relative_heldout_error">Relative held-out error · lowest first</option>
<option value="averaged_view_mse">Averaged-view MSE · lowest first</option>
<option value="normalized_heldout_mse">Normalized held-out MSE · lowest first</option>
<option value="heldout_r2">Improvement over average (R²) · highest first</option></select>
<label for="search">Find a neuron, region, or cell type</label><input id="search" placeholder="132, ACB, CP, D1, D2…" type="search">
<div id="metricExplanation"></div><div id="count" aria-live="polite"></div><div id="list" aria-label="Ranked neurons"></div>
</aside><main class="viewer">
<div class="toolbar"><div><h2 id="unitTitle"></h2><div id="position"></div></div>
<div class="navigation"><button id="previous" type="button">Previous</button><button id="next" type="button">Next</button></div></div>
<div id="metrics"></div><p id="displayNote" class="note"></p>
<a id="imageLink" target="_blank" rel="noopener"><img id="figure" alt="Select a neuron to view its response comparison"></a>
<p id="empty" class="empty" hidden>No neurons match this filter.</p>
</main></div>
<script id="data" type="application/json">__DATA__</script>
<script>
const data=JSON.parse(document.getElementById('data').textContent);
const controls={sort:document.getElementById('sort'),search:document.getElementById('search'),list:document.getElementById('list')};
const descriptions={relative_heldout_error:'Model error ÷ neuron-mean reference error. 1 = reference; lower is better.',
averaged_view_mse:'Squared difference between the displayed averages (spikes/bin)². All trials; lower is better.',
normalized_heldout_mse:'Native-bin hidden validation error on the fixed neuron scale. Lower is better.',
heldout_r2:'Improvement over the neuron-mean reference. 0 = no gain; higher is better.'};
let filtered=[],current=null;
const finite=x=>x!==null&&Number.isFinite(x);
const format=x=>finite(x)?(Math.abs(x)>=1000?x.toExponential(2):x.toPrecision(4)):'undefined';
function selectUnit(id,updateHash=true){
  const row=filtered.find(r=>r.unit_id===id);if(!row)return;
  current=id;
  for(const button of controls.list.querySelectorAll('button'))button.setAttribute('aria-pressed',String(Number(button.dataset.id)===id));
  document.getElementById('unitTitle').textContent=`Unit ${id} · ${row.region} · ${row.cell_type}`;
  document.getElementById('position').textContent=`Rank ${row.rank} of ${data.length} by the selected metric`;
  const metrics=document.getElementById('metrics');metrics.replaceChildren();
  for(const [label,key] of [['Relative held-out error','relative_heldout_error'],['Averaged-view MSE','averaged_view_mse'],['Held-out R²','heldout_r2']]){
    const box=document.createElement('div'),name=document.createElement('span'),value=document.createElement('strong');
    name.textContent=label;value.textContent=format(row[key]);box.append(name,value);metrics.append(box);
  }
  document.getElementById('displayNote').textContent=`${row.trial_count} displayed trials; ${row.heldout_trial_count} held-out center trials. Negative predicted counts set to zero for the display: ${(100*row.negative_prediction_fraction).toFixed(1)}% of native bins.`;
  const image=document.getElementById('figure');image.src=row.image;image.alt=`Unit ${id}: observed and predicted five-trial average responses`;
  document.getElementById('imageLink').href=row.image;document.getElementById('imageLink').hidden=false;
  document.getElementById('empty').hidden=true;
  const index=filtered.findIndex(r=>r.unit_id===id);
  document.getElementById('previous').disabled=index<=0;document.getElementById('next').disabled=index>=filtered.length-1;
  if(updateHash)history.replaceState(null,'',`#unit=${id}`);
}
function render(){
  const key=controls.sort.value,descending=key==='heldout_r2',query=controls.search.value.trim().toLowerCase();
  const sorted=data.slice().sort((a,b)=>{
    if(!finite(a[key]))return finite(b[key])?1:a.unit_id-b.unit_id;
    if(!finite(b[key]))return -1;
    return (descending?b[key]-a[key]:a[key]-b[key])||a.unit_id-b.unit_id;
  }).map((r,i)=>({...r,rank:i+1}));
  filtered=sorted.filter(r=>!query||(/^\d+$/.test(query)?String(r.unit_id)===query:`${r.unit_id} ${r.region} ${r.cell_type}`.toLowerCase().includes(query)));
  document.getElementById('metricExplanation').textContent=descriptions[key];
  document.getElementById('count').textContent=`${filtered.length} of ${data.length} neurons`;
  controls.list.replaceChildren();
  for(const row of filtered){
    const button=document.createElement('button');button.className='neuron';button.type='button';button.dataset.id=row.unit_id;
    const title=document.createElement('strong'),detail=document.createElement('small');
    title.textContent=`${row.rank}. Unit ${row.unit_id} · ${row.region} · ${row.cell_type}`;
    detail.textContent=`${key==='heldout_r2'?'R²':'Error'}: ${format(row[key])}`;
    button.append(title,detail);button.addEventListener('click',()=>selectUnit(row.unit_id));controls.list.append(button);
  }
  if(filtered.length)selectUnit(filtered.some(r=>r.unit_id===current)?current:filtered[0].unit_id);
  else{
    current=null;document.getElementById('unitTitle').textContent='No matching neurons';document.getElementById('position').textContent='';
    document.getElementById('metrics').replaceChildren();document.getElementById('displayNote').textContent='';
    document.getElementById('imageLink').hidden=true;document.getElementById('empty').hidden=false;
    document.getElementById('previous').disabled=true;document.getElementById('next').disabled=true;
  }
}
controls.sort.addEventListener('change',render);controls.search.addEventListener('input',render);
for(const [id,delta] of [['previous',-1],['next',1]])document.getElementById(id).addEventListener('click',()=>{
  const index=filtered.findIndex(r=>r.unit_id===current)+delta;if(filtered[index])selectUnit(filtered[index].unit_id);
});
const requested=new URLSearchParams(location.hash.slice(1)).get('unit');if(requested!==null)current=Number(requested);
window.addEventListener('hashchange',()=>{const id=Number(new URLSearchParams(location.hash.slice(1)).get('unit'));if(filtered.some(r=>r.unit_id===id))selectUnit(id,false);});
render();
</script></body></html>'''.replace('__DATA__', encoded)
    (output/'index.html').write_text(html)
    print(f'Gallery: {output / "index.html"}', flush=True)
