"""Read the count matrix at the beginning of the public GEO object. Cache verified byte ranges."""
import subprocess,pathlib,sys,re,os,hashlib,concurrent.futures,time
P=pathlib.Path(__file__).resolve().parent
def fetch(strain,start,end):
 url=f'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE193nnn/GSE193346/suppl/GSE193346_{strain}_seurat_object.rds.gz'
 folder=P/'ranges'/strain
 folder.mkdir(parents=True,exist_ok=True)
 dst=folder/f'{start:010}.part'
 if dst.exists() and dst.stat().st_size==end-start+1:return dst
 hdr=dst.with_suffix('.hdr')
 tmp=dst.with_suffix('.tmp')
 t=time.monotonic()
 for trial in range(4):
  cmd=['curl','-sSfL','--connect-timeout','25','--max-time','210','-r',f'{start}-{end}','--max-filesize',str(end-start+1),'-D',str(hdr),'-o',str(tmp),url]
  r=subprocess.run(cmd)
  if r.returncode==0 and tmp.stat().st_size==end-start+1 and re.search(rf'content-range: bytes {start}-{end}/[0-9]+',hdr.read_text(),re.I):
   tmp.replace(dst)
   print(strain,start//(1<<20),dst.stat().st_size//(1<<20),int(time.monotonic()-t),hashlib.sha256(dst.read_bytes()).hexdigest()[:12],flush=True)
   return dst
  time.sleep(1+trial*4)
 raise RuntimeError(f'GEO {strain} {start} {end}')
if __name__=='__main__':
 strain,begin,end=sys.argv[1:4];begin=int(begin);end=int(end)
 assert strain in ('C57BL6','CD1')
 assert 0<=begin<end<=640 and begin%8==0 and end%8==0
 with concurrent.futures.ThreadPoolExecutor(max_workers=2)as pool:
  list(pool.map(lambda i:fetch(strain,i*2**20,(i+8)*2**20-1),range(begin,end,8)))
