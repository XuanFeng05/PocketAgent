const {chromium} = require('playwright');
const {pathToFileURL} = require('node:url');
const fs = require('node:fs/promises');
const path = require('node:path');

(async () => {
  const folder = process.argv[2];
  const browser = await chromium.launch({executablePath: process.env.EDGE_PATH ||
    'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe', headless:true});
  try {
    const page = await browser.newPage({viewport:{width:1100,height:820}});
    const errors=[];
    page.on('pageerror', error => errors.push(String(error)));
    await page.goto(pathToFileURL(path.join(folder,'blind_cases.html')).href);
    const pick = page.getByRole('button',{name:'选择 A',exact:true});
    await pick.click();
    await page.locator('#reason').fill('synthetic interaction check');
    await page.locator('#next').click();
    await page.locator('#cash').click();
    await page.reload();
    if (!(await page.locator('#cash').getAttribute('class')).includes('active')) throw Error('state lost');
    await page.locator('#prev').click();
    if (await page.locator('#reason').inputValue() !== 'synthetic interaction check') throw Error('reason lost');
    const download = page.waitForEvent('download');
    await page.locator('#export').click();
    const item = await download;
    const data=JSON.parse(await fs.readFile(await item.path(),'utf8'));
    if (Object.keys(data.answers).length!==2) throw Error('export count');
    await fs.writeFile(path.join(folder,'synthetic_ui_answers.json'),JSON.stringify(data));
    await page.setViewportSize({width:375,height:780});
    await page.reload();
    if (!(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth))) throw Error('mobile width');
    if(errors.length) throw Error(errors.join('\n'));
    console.log('Verified selection, navigation, local persistence, download and mobile width in an isolated browser.');
  } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
