"""Local sortable gallery for neuron-level trial-modulation correlations."""
import json
from html import escape


def write_gallery(scores, output, selection_note=''):
    records = json.loads(scores.to_json(orient='records'))
    encoded = json.dumps(records, allow_nan=False).replace('<', '\\u003c')
    page = r'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>December 10 · Trial modulation gallery</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f6f8;color:#222;font:15px system-ui;line-height:1.45}
p{margin:8px 0}a{color:#245c95}
.layout{display:grid;grid-template-columns:310px minmax(0,1fr);gap:15px;padding:16px}
aside,main{background:white;border:1px solid #ddd;border-radius:8px;padding:14px;min-width:0}
aside{position:sticky;top:12px;align-self:start}label{font-weight:600;font-size:13px;display:block;margin:0 0 5px}
select,input{width:100%;font:inherit;padding:8px;border:1px solid #bbc3cc;border-radius:4px;margin-bottom:12px}
input[type=checkbox]{width:auto;margin-right:6px}button{font:inherit;border:1px solid #c5ccd5;border-radius:5px;background:white;padding:6px 10px;cursor:pointer}
button:disabled{opacity:.4;cursor:default}#list{max-height:65vh;overflow:auto}.unit{display:block;width:100%;text-align:left;margin:5px 0;padding:8px}
.unit[aria-pressed=true]{border-color:#2c69a8;background:#edf4fc}.unit small{display:block;color:#555;font-size:12px}
.toolbar{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap}h2{font-size:21px;margin:0}
.metrics{display:flex;gap:25px;flex-wrap:wrap;margin:15px 0}.metrics strong{font-size:23px;display:block}.metrics span{font-size:12px;color:#555}
#figure{width:100%;height:auto;display:block}
#count,#position{font-size:12px;color:#555}.positive{color:#86329e}.negative{color:#176ea1}
@media(max-width:900px){.layout{grid-template-columns:1fr}aside{position:static}#list{max-height:220px}}
</style></head><body>
<div class="layout"><aside>
<label for="sort">Order neurons</label><select id="sort">
<option value="delta_desc">Δr: reconstruction advantage first</option>
<option value="delta_asc">Δr: GLM advantage first</option>
<option value="reconstruction_r">Reconstruction correlation: highest first</option>
<option value="glm_r">GLM correlation: highest first</option>
<option value="unit_id">Unit ID</option></select>
<label for="search">Find neuron, anatomy, or cell type</label><input id="search" placeholder="132, ACB, D1…">
<label><input type="checkbox" id="rankedOnly">Only neurons with enough data to rank</label>
<p id="count"></p><div id="list"></div></aside>
<main><div class="toolbar"><h2 id="title"></h2><div><button id="previous">Previous</button> <button id="next">Next</button></div></div>
<p>__SELECTION_NOTE__</p>
<p id="position"></p><div class="metrics" id="metrics"></div>
<a id="fullsize" target="_blank"><img id="figure" alt="Raw, GLM, and reconstruction heatmaps"></a>
</main></div><script>
const rows=__DATA__;
const byId=id=>document.getElementById(id);
const format=v=>v===null||v===undefined?'n/a':Number(v).toFixed(3);
const signed=v=>v===null||v===undefined?'n/a':(v>=0?'+':'')+Number(v).toFixed(3);
let filtered=[],selected=rows[0].unit_id;
function show(id){
 selected=id;const row=rows.find(r=>r.unit_id===id);const position=filtered.findIndex(r=>r.unit_id===id);
 byId('title').textContent=`Unit ${id} · ${row.region} · ${row.cell_type}`;
 byId('position').textContent=`${position+1} of ${filtered.length} displayed · ${row.rank===null?row.status:'Overall Δr rank '+row.rank}`;
 byId('metrics').innerHTML=`<div><span>Reconstruction − GLM</span><strong class="${row.delta_r>=0?'positive':'negative'}">${signed(row.delta_r)}</strong></div><div><span>Reconstruction r</span><strong>${format(row.reconstruction_r)}</strong></div><div><span>GLM r</span><strong>${format(row.glm_r)}</strong></div>`;
 byId('figure').src=row.image;byId('fullsize').href=row.image;
 for(const button of byId('list').children)button.setAttribute('aria-pressed',Number(button.dataset.id)===id);
 byId('previous').disabled=position<=0;byId('next').disabled=position>=filtered.length-1;
}
function rebuild(){
 const query=byId('search').value.toLowerCase().trim(),order=byId('sort').value;
 filtered=rows.filter(r=>(!byId('rankedOnly').checked||r.rankable)&&(`${r.unit_id} ${r.region} ${r.cell_type}`.toLowerCase().includes(query)));
 filtered.sort((a,b)=>{if(order==='unit_id')return a.unit_id-b.unit_id;if(a.rankable!==b.rankable)return Number(b.rankable)-Number(a.rankable);const key=order.startsWith('delta')?'delta_r':order;const av=a[key],bv=b[key];if(av===null)return bv===null?a.unit_id-b.unit_id:1;if(bv===null)return -1;return (order==='delta_asc'?av-bv:bv-av)||a.unit_id-b.unit_id});
 byId('count').textContent=`${filtered.length} neurons shown · ${rows.filter(r=>r.rankable).length} rankable / ${rows.length} total`;
 byId('list').replaceChildren();
 for(const row of filtered){const button=document.createElement('button');button.className='unit';button.dataset.id=row.unit_id;const title=document.createElement('strong');title.textContent=`${row.rank===null?'—':row.rank+'.'} Unit ${row.unit_id} · ${row.region} · ${row.cell_type}`;const detail=document.createElement('small');detail.textContent=`Δr ${signed(row.delta_r)} · ${row.contributing_trials} trials${row.rankable?'':' · '+row.status}`;button.append(title,detail);button.onclick=()=>show(row.unit_id);byId('list').append(button)}
 document.querySelector('main').hidden=filtered.length===0;
 if(filtered.length)show(filtered.some(r=>r.unit_id===selected)?selected:filtered[0].unit_id);
}
byId('previous').onclick=()=>show(filtered[filtered.findIndex(r=>r.unit_id===selected)-1].unit_id);
byId('next').onclick=()=>show(filtered[filtered.findIndex(r=>r.unit_id===selected)+1].unit_id);
byId('sort').onchange=()=>{selected=null;rebuild()};byId('search').oninput=rebuild;byId('rankedOnly').onchange=rebuild;
rebuild();
</script></body></html>'''
    (output / 'index.html').write_text(page.replace('__DATA__', encoded).replace('__SELECTION_NOTE__', escape(selection_note)))
