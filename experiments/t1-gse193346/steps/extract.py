"""Extract only the four approved age groups from the GEO RNA count slot. Reads a double-gzipped XDR RDS prefix as inert arrays, no R code."""
from pathlib import Path
import numpy as np, hashlib, struct, json, gzip, csv, sys, zlib
from scipy import sparse
P=Path(__file__).resolve().parent
def chunks(folder):
 f=zlib.decompressobj(31);g=zlib.decompressobj(31);prev=0
 for p in sorted(Path(folder).glob('*.part')):
  if int(p.stem)!=prev:return
  prev+=p.stat().st_size
  with p.open('rb')as inp:
   while b:=inp.read(128*1024):
    yield g.decompress(f.decompress(b))
def checksum(p):
 with Path(p).open('rb')as h:return hashlib.file_digest(h,'sha256').hexdigest()
def extract(strain,meta,allow):
 rows={r['']:r for r in csv.DictReader(gzip.open(meta,'rt')) if r['stage'] in allow}
 parts=P/'ranges'/strain; buf=bytearray(); stop=2_000_000_000
 for block in chunks(parts):
  buf.extend(block)
  if stop==2_000_000_000 and len(buf)>112:
   assert buf[:2]==b'X\n' and buf[77:83]==b'counts' and buf[103:104]==b'i'
   nnz=struct.unpack_from('>I',buf,108)[0]
   stop=112+12*nnz+2_500_000
  if len(buf)>=stop:break
 print(strain,'bytes decoded',len(buf),'count slot',nnz,flush=True)
 def num(i):return struct.unpack_from('>I',buf,i)[0]
 def attr(i,name,t):
  tag=b'\x00\x00\x04\x02\x00\x00\x00\x01\x00\x04\x00\x09'+struct.pack('>I',len(name))+name
  assert buf[i:i+len(tag)]==tag,(i,name,buf[i:i+40])
  k=i+len(tag);assert num(k)==t
  return num(k+4),k+8
 psize,ipos=attr(112+nnz*4,b'p',13)
 p=np.frombuffer(buf,offset=ipos,count=psize,dtype='>i4').astype('i4')
 assert p[0]==0 and p[-1]==nnz and np.all(np.diff(p)>0)
 count,di=attr(ipos+4*psize,b'Dim',13);assert count==2
 genes,cells=num(di),num(di+4)
 assert cells+1==psize
 count,k=attr(di+8,b'Dimnames',19);assert count==2
 def strings(k,n):
  assert num(k)==16 and num(k+4)==n
  k+=8;out=[]
  for j in range(n):
   assert num(k)&255==9
   l=num(k+4);assert 0<l<2048
   out.append(buf[k+8:k+8+l].decode('utf-8')); k+=8+l
  assert len(set(out))==n
  return out,k
 g,k=strings(k,genes);ids,k=strings(k,cells)
 assert set(rows).issubset(set(ids))
 count,off=attr(k,b'x',14);assert count==nnz
 print('Counts matrix',genes,cells,'end needed',off+nnz*8,flush=True)
 if len(buf)<off+nnz*8:raise EOFError('Fetch a further range and retry.')
 facts={'object_gene_count':genes,'object_cells':cells,'matrix':'RNA counts','protocol_stages':list(allow),'meta_sha256':checksum(meta),'prefix_sha256':{u.name:checksum(u) for u in sorted(parts.glob('*.part'))},'verified_stages':{}}
 ind=np.frombuffer(buf,dtype='>i4',offset=112,count=nnz);vals=np.frombuffer(buf,dtype='>f8',offset=off,count=nnz)
 folder=P/'input'/strain;folder.mkdir(exist_ok=True,parents=True)
 for age in allow:
  kept=np.array([i for i,barcode in enumerate(ids)if barcode in rows and rows[barcode]['stage']==age])
  assert len(kept)>0
  pic=np.concatenate([np.arange(p[i],p[i+1],dtype='i4')for i in kept])
  xv=vals[pic].astype('f4');xi=ind[pic].astype('i4')
  assert (xv>0).all()and (xv==np.round(xv)).all()
  ptr=np.r_[0,np.diff(p)[kept].cumsum()]
  z=sparse.csr_matrix((xv,xi,ptr),shape=(len(kept),genes))
  assert z.has_canonical_format and (xi<genes).all() and (xi>=0).all()
  assert np.array_equal(np.diff(z.indptr),[int(rows[ids[i]]['nFeature_RNA'])for i in kept])
  assert np.array_equal(z.sum(1).A1,[int(rows[ids[i]]['nCount_RNA'])for i in kept])
  meta_hash=hashlib.sha256(('\n'.join(ids[i] for i in kept)).encode()).hexdigest()
  mat_hash=hashlib.sha256()
  for arr in (z.indptr,z.indices,z.data):mat_hash.update(arr.tobytes())
  facts['verified_stages'][age]={'rows':len(kept),'ids_sha256':meta_hash,'count_array_sha256':mat_hash.hexdigest(),'counts_and_features_each_match':True}
  sparse.save_npz(folder/(age+'.npz'),z)
  print(age,z.shape,'counts match metadata on every selected row',flush=True)
 (folder/'genes.txt').write_text('\n'.join(g)+'\n')
 facts['genes_sha256']=checksum(folder/'genes.txt')
 (folder/'record.json').write_text(json.dumps(facts,indent=2)+'\n')
if __name__=='__main__':
 extract('C57BL6',Path(sys.argv[1]),('E14.5','E15.5','E16.5','E18.5'))
