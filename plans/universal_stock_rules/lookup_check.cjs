const { chromium }=require('playwright');
const { pathToFileURL }=require('node:url');
const path=require('node:path');
(async()=>{
 const browser=await chromium.launch({executablePath:process.env.EDGE_PATH||'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',headless:true});
 try{
  const page=await browser.newPage({viewport:{width:1050,height:720}});
  const errors=[];page.on('pageerror',e=>errors.push(String(e)));
  await page.goto(pathToFileURL(path.resolve(process.argv[2])).href);
  if(!(await page.locator('#heading').innerText()).includes('002290.SZ'))throw Error('Default ticker');
  await page.locator('#code').fill('688599');await page.locator('form button').click();
  const main=page.locator('#rows tr').filter({hasText:'2022–2025'});
  if(!(await main.innerText()).includes('-29.31%'))throw Error(await main.innerText());
  await page.locator('#rule').selectOption('2');
  const r=page.waitForEvent('download');await page.locator('#export').click();
  if(!(await r).suggestedFilename().includes('688599.SH'))throw Error('Wrong download');
  await page.locator('#code').fill('999999');await page.locator('form button').click();if(!(await page.locator('#export').isDisabled()))throw Error('Missing invalid ticker state');
  await page.setViewportSize({width:375,height:760});await page.locator('#code').fill('002290');await page.locator('form button').click();
  if(!(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth)))throw Error('Mobile overflow');
  if(errors.length)throw Error(errors.toString());
  console.log('Verified local search, loss example, rule switching, export, unknown code and mobile layout.');
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
