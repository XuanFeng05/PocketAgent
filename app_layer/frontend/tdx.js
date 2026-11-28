(() => {
  const el = id => document.getElementById(id);
  const labels = {daily:'日线', '1min':'1 分钟', '5min':'5 分钟', daily_view:'浏览日线',
                  intraday:'分时点', quote:'行情快照', fundamentals:'基础资料', other:'原文件'};
  const selected = new Set();
  const pageSize = 40;
  let root = 'runtime_layer/tdx_data', scan, focused, jobId, timer;
  let page = 0, revision = 0, previewId = 0, busy = false, active = false;
  const kinds = () => getCheckedValues('.tdxKind');
  const group = k => k.split(':',1)[0];
  const label = k => labels[k] || ('原文件 · ' + k.split('/').pop());
  const status = msg => { el('tdxStatus').textContent = msg; };

  function syncActions() {
    el('tdxStart').textContent = '导入勾选项（' + selected.size + '）';
    el('tdxStart').disabled = busy || active || !scan || !selected.size || !kinds().length;
    el('tdxCancel').disabled = !active;
  }
  function forgetScan() {
    revision++; previewId++; scan = null; focused = null; page = 0; selected.clear();
    el('tdxWorkspace').hidden = true;
    el('tdxSourcePreview').replaceChildren();
    el('tdxChart').hidden = true;
    el('tdxDataset').hidden = true;
    el('tdxUntilLabel').hidden = true;
    el('tdxUntil').value = '';
    el('tdxHeading').textContent = '导入前预览';
    el('tdxInfo').textContent = '点击品种名称查看源数据。';
    el('tdxScanStatus').textContent = '请选择或扫描目录。';
    syncActions();
  }

  function matches() {
    if (!scan) return [];
    const search = el('tdxSearch').value.trim().toUpperCase();
    const scope = el('tdxScope').value;
    const enabled = kinds();
    return scan.items.filter(item => {
      const file = item.symbol.startsWith('@');
      return (scope === 'all' || file === (scope === 'files'))
        && (item.symbol + ' '+item.name).toUpperCase().includes(search)
        && item.kinds.some(k => enabled.includes(group(k)));
    });
  }
  function render() {
    const rows = matches();
    const pages = Math.max(1, Math.ceil(rows.length / pageSize));
    page = Math.max(0, Math.min(pages-1, page));
    const body = el('tdxItems');
    body.replaceChildren();
    for (const item of rows.slice(page*pageSize, (page+1)*pageSize)) {
      const row = body.insertRow();
      const input = document.createElement('input');
      input.type = 'checkbox'; input.checked = selected.has(item.symbol);
      input.setAttribute('aria-label', '导入 ' + item.symbol);
      input.onchange = () => {
        if (input.checked) selected.add(item.symbol); else selected.delete(item.symbol);
        syncActions();
      };
      row.insertCell().append(input);
      const button = document.createElement('button');
      button.type = 'button'; button.className = 'tdx-symbol';
      button.textContent = [item.symbol.replace(/^@/,''),item.name].filter(Boolean).join(' ');
      button.onclick = () => focusItem(item);
      row.insertCell().append(button);
      row.insertCell().textContent = [...new Set(item.kinds.map(k => labels[group(k)]))].join(' · ');
      if (focused?.symbol === item.symbol) row.classList.add('tdx-focused');
    }
    el('tdxPage').textContent = rows.length + ' 项 · ' + (page+1) + ' / ' + pages;
    el('tdxPrev').disabled = page === 0;
    el('tdxNext').disabled = page+1 >= pages;
    syncActions();
  }

  async function scanFolder() {
    forgetScan();
    const version = revision;
    el('tdxScanStatus').textContent = '正在读取行情目录和共享缓存索引…';
    try {
      const {data} = await apiPost('/api/data/tdx/scan', {source_root:el('tdxSource').value.trim()});
      if (version !== revision) return;
      scan = data;
      const securities = data.items.filter(r => !r.symbol.startsWith('@')).length;
      el('tdxScanStatus').textContent = securities + ' 个品种，' + (data.items.length-securities)
        + ' 个公共或其他资料文件。' + (data.empty_files ? '另有 '+data.empty_files+' 个空文件。' : '') + data.warnings.join('；');
      el('tdxWorkspace').hidden = false;
      render();
      const first = matches()[0];
      if (first) await focusItem(first);
    } catch (e) { if (version === revision) el('tdxScanStatus').textContent = e.message; }
  }

  function addTable(target, rows) {
    if (!rows?.length) return;
    const table = document.createElement('table'), columns = Object.keys(rows[0]);
    const header = table.createTHead().insertRow();
    for (const col of columns) {
      const th=document.createElement('th'); th.textContent=col; header.append(th);
    }
    const body=table.createTBody();
    for (const record of rows) {
      const row=body.insertRow();
      for (const col of columns) row.insertCell().textContent = record[col] ?? '';
    }
    target.append(table);
  }

  function chart(data) {
    const canvas = el('tdxChart'), rows = data.preview || [];
    const bars = data.type === 'bars';
    canvas.hidden = !(rows.length && (bars || data.type === 'line'));
    if (canvas.hidden) return;
    const w = Math.max(260, canvas.clientWidth), h = 210, ratio = window.devicePixelRatio || 1;
    canvas.width = Math.round(w*ratio); canvas.height = h*ratio;
    const ctx=canvas.getContext('2d'); ctx.scale(ratio,ratio);
    const low = Math.min(...rows.map(r => bars ? r.low : Math.min(r.price,r.average_price)));
    const high = Math.max(...rows.map(r => bars ? r.high : Math.max(r.price,r.average_price)));
    const span = high-low || Math.max(Math.abs(high)*0.001,0.01);
    const dy = val => 12 + (high-val)*150/span;
    const step = (w-64)/rows.length, dx = i => 52+(i+0.5)*step;
    ctx.font='11px system-ui';ctx.fillStyle='#475569';ctx.strokeStyle='#dbe3ea';
    for (const v of [high, (high+low)/2, low]) {
      ctx.beginPath(); ctx.moveTo(48,dy(v));ctx.lineTo(w-4,dy(v));ctx.stroke();
      ctx.fillText(v.toFixed(2),2,dy(v)+3);
    }
    if (bars) {
      rows.forEach((r,i) => {
        ctx.strokeStyle=ctx.fillStyle=r.close>=r.open?'#c24146':'#16785b';
        ctx.beginPath();ctx.moveTo(dx(i),dy(r.low));ctx.lineTo(dx(i),dy(r.high));ctx.stroke();
        const size=Math.max(1,step*0.65);
        ctx.fillRect(dx(i)-size/2,dy(Math.max(r.open,r.close)),size,Math.max(1,Math.abs(dy(r.open)-dy(r.close))));
      });
    } else {
      for (const [key,color] of [['price','#2563eb'],['average_price','#af6800']]) {
        ctx.strokeStyle=color;ctx.beginPath();
        rows.forEach((r,i) => i ? ctx.lineTo(dx(i),dy(r[key])) : ctx.moveTo(dx(i),dy(r[key])));
        ctx.stroke();
      }
    }
    const stamp = i => String(rows[i].datetime).replace('T',' ').slice(0,16);
    ctx.fillStyle='#475569';ctx.textAlign='left';ctx.fillText(stamp(0),4,193);
    ctx.textAlign='right';ctx.fillText(stamp(rows.length-1),w-4,193);
  }

  async function preview() {
    if (!focused || !scan) return;
    const token = ++previewId, kind = el('tdxDataset').value;
    el('tdxSourcePreview').replaceChildren();el('tdxChart').hidden=true;
    el('tdxInfo').textContent='读取源数据…';
    try {
      const {data} = await apiPost('/api/data/tdx/preview', {scan_id:scan.scan_id,symbol:focused.symbol,
                                   dataset:kind,until:el('tdxUntil').value});
      if (token !== previewId) return;
      const caption = data.type === 'bars' ? ' · 红涨绿跌' : data.type === 'line' ? ' · 蓝线为价格，橙线为均价' : '';
      el('tdxUntilLabel').hidden = data.type === 'native';
      el('tdxInfo').textContent = data.source+' · '+(data.rows == null ? data.bytes+' 字节 · '+data.note :
        data.rows+' 条 · '+data.first+' 至 '+data.last+' · '+data.days+' 个日期 · 本次预览 '+data.preview.length+' 条'+caption);
      chart(data);
      if (data.text) el('tdxSourcePreview').textContent = data.text;
      else addTable(el('tdxSourcePreview'),data.preview?.slice(-8));
    } catch (e) { if (token === previewId) el('tdxInfo').textContent=e.message; }
  }
  async function focusItem(item) {
    focused=item;
    el('tdxHeading').textContent=[item.symbol.replace(/^@/,''),item.name].filter(Boolean).join(' ');
    const select=el('tdxDataset'), previous=select.value;
    const available=item.kinds.filter(k=>kinds().includes(group(k))).sort(
      (a,b) => Object.keys(labels).indexOf(group(a))-Object.keys(labels).indexOf(group(b)));
    select.replaceChildren(...available.map(k=>new Option(label(k),k)));
    if (available.includes(previous)) select.value=previous;
    select.hidden=false;
    render(); await preview();
  }

  async function poll() {
    try {
      const {job} = await apiGet('/api/jobs/'+encodeURIComponent(jobId));
      active=['queued','running'].includes(job.status); syncActions();
      const info=job.result;
      if(info?.storage_root) root=info.storage_root;
      status(job.status+' · '+(job.completed||0)+'/'+(job.total||'…')+' 项 · '+(info
        ? '导入 '+info.imported+' 组，原格式保存 '+(info.native||0)+' 个，缺少 '+info.missing+' 组，失败 '+info.failed+' 组。报告 '+info.report
        : job.error || job.message || ''));
      if(active) timer=setTimeout(poll,1000);
    } catch(e) { status(e.message); active=false; syncActions(); }
  }

  el('tdxSource').oninput=forgetScan;
  el('tdxScan').onclick=scanFolder;
  el('tdxChoose').onclick=async () => {
    const btn=el('tdxChoose');btn.disabled=true;
    try {
      const {data}=await apiPost('/api/data/tdx/choose-directory',{source_root:el('tdxSource').value.trim()});
      if(data.path){el('tdxSource').value=data.path;await scanFolder();}
    } catch(e){el('tdxScanStatus').textContent=e.message;} finally{btn.disabled=false;}
  };
  for(const id of ['tdxSearch','tdxScope']) el(id).addEventListener(id==='tdxSearch'?'input':'change',()=>{page=0;render();});
  document.querySelectorAll('.tdxKind').forEach(box=>box.addEventListener('change',()=>{
    const enabled=kinds();
    for(const item of scan?.items || []) if(!item.kinds.some(k=>enabled.includes(group(k)))) selected.delete(item.symbol);
    page=0;render();
    if(focused?.kinds.some(k=>enabled.includes(group(k)))) focusItem(focused);
    else {focused=null;previewId++;el('tdxDataset').hidden=true;el('tdxChart').hidden=true;
      el('tdxInfo').textContent='点击一个品种预览';el('tdxSourcePreview').replaceChildren();}
  }));
  el('tdxDataset').onchange=preview;
  el('tdxUntil').onchange=preview;
  el('tdxPrev').onclick=()=>{page--;render();};el('tdxNext').onclick=()=>{page++;render();};
  el('tdxClear').onclick=()=>{selected.clear();render();};
  el('tdxSelect').onclick=()=>{matches().forEach(item=>selected.add(item.symbol));render();};
  el('tdxUniverse').onclick=async ()=>{
    const current=scan;
    try {
      const {data}=await apiGet('/api/data/symbols/file?path='+encodeURIComponent(DEFAULT_DOWNLOAD_SYMBOLS_FILE));
      if(scan!==current) return;
      const pool=new Set(data.symbols), enabled=kinds();
      scan.items.filter(item=>pool.has(item.symbol)&&item.kinds.some(k=>enabled.includes(group(k)))).forEach(item=>selected.add(item.symbol));
      render();
    } catch(e){status(e.message);}
  };
  el('tdxStart').onclick=async ()=>{
    if(!scan||!selected.size||active||busy) return;
    clearTimeout(timer);busy=true;syncActions();
    try {
      const {data}=await apiPost('/api/data/tdx/import',{scan_id:scan.scan_id,selection:[...selected],datasets:kinds()});
      jobId=data.job_id;root=data.storage_root;active=true;await poll();
    }catch(e){status(e.message);} finally{busy=false;syncActions();}
  };
  el('tdxCancel').onclick=async ()=>{
    try{await apiPost('/api/jobs/'+encodeURIComponent(jobId)+'/cancel',{});status('等待当前品种结束…');}catch(e){status(e.message);}
  };
  el('tdxOpen').onclick=async ()=>{
    el('visualDbPath').value=root;el('dataDbPath').value=root;
    el('visualSymbolInput').value=focused && !focused.symbol.startsWith('@') ? focused.symbol : '';
    showSection('visualization');await refreshInventory();
  };
  el('tdxPreview').onclick=async ()=>{
    const panel=el('tdxPreviewResult');
    try{
      const p=new URLSearchParams({symbol:el('tdxPreviewSymbol').value.trim(),dataset:el('tdxPreviewKind').value});
      const {data}=await apiGet('/api/data/tdx/cache?'+p);
      panel.textContent=data.file? data.rows+' 条 · '+data.file:'尚无此类快照。';addTable(panel,data.preview);
    }catch(e){panel.textContent=e.message;}
  };
  apiGet('/api/jobs').then(({jobs})=>{
    if(jobId) return;
    const latest=jobs.filter(j=>j.type==='tdx_import').pop();
    if(latest){jobId=latest.job_id;poll();}
  }).catch(e=>status(e.message));
})();
