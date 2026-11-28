import hashlib,json
import importlib.util
from study_paths import J,R

reader_path = J / "gbbq_reader.py"
expected_sha = "e28fae76760b1247a960cab285aa357c2d263b3212e7cabfb3f1ebfcc127d6ba"
if hashlib.sha256(reader_path.read_bytes()).hexdigest() != expected_sha:
    raise ValueError("The local reader must match the pinned pytdx 1.72 module.")
spec = importlib.util.spec_from_file_location("pinned_gbbq", reader_path)
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)
GbbqReader = reader.GbbqReader
g=next((R/'runtime_layer/reference_archives/cleanup_tdx_markets_20261129/source_snapshots').glob('*/T0002/hq_cache/gbbq'))
df=GbbqReader().get_df(g);print(df.columns.to_list(),df.shape,df['category'].value_counts().to_dict(),flush=True)
df.columns=['market','code','date','category','cash','rights_price','bonus','rights']
df=df[df.market.isin([0,1]) & df.code.str.fullmatch(r'\d{6}')].copy()
df['symbol']=df.code+'.'+df.market.map({0:'SZ',1:'SH'});df.to_parquet(J/'market_actions.parquet',index=False)
print(df.loc[df.symbol.eq('000001.SZ') & df.category.eq(1)].tail(7).to_string(index=False))
print('recent splits',df[(df.date>=20190101)&(df.category==11)].head(9).to_string(index=False))
(J/'action_provenance.json').write_text(json.dumps(dict(path=str(g),sha256=hashlib.sha256(g.read_bytes()).hexdigest(),n=len(df),event_dates=[int(df.date.min()),int(df.date.max())]),indent=2))
