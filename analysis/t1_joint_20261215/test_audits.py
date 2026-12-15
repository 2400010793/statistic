"""Small tests for the audit logic, including deliberate changes only in temporary copies."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import shutil
import tempfile
import unittest

from summarize import read, save, csv_read, csv_write
from verify import verify_base, verify_allocation
from verify_diagnostics import audit_boundaries, audit_mixture, audit_profile, audit_contrasts

DATA=Path(__file__).resolve().parent/'run_001'


class NegativeControls(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out=Path(self.tmp.name)
        for pattern in ('*.json','*.csv'):
            for f in DATA.glob(pattern):shutil.copyfile(f,self.out/f.name)
        self.meta=read(self.out/'summary.json')['provenance']

    def change_numeric(self,name,col,amount):
        p=self.out/name
        rows=csv_read(p)
        rows[0][col]+=amount
        csv_write(p,rows)

    def test_dropped_pool(self):
        p=self.out/'records.csv'
        csv_write(p,csv_read(p)[:-1])
        with self.assertRaises(AssertionError):verify_base(self.out)

    def test_covariance_cross_term(self):
        self.change_numeric('records.csv','gene_inner',1.)
        with self.assertRaises(AssertionError):verify_base(self.out)

    def test_missing_support_incorrectly_counted(self):
        self.change_numeric('records.csv','missing',.01)
        with self.assertRaises(AssertionError):verify_base(self.out)

    def test_quota_budget(self):
        self.change_numeric('allocation_records.csv','budget',1)
        with redirect_stdout(io.StringIO()):f,meta,rows=verify_base(self.out)
        with self.assertRaises(AssertionError):verify_allocation(self.out,f,meta,rows)

    def test_changed_group_coverage(self):
        self.change_numeric('boundary_records.csv','excluded',.1)
        with self.assertRaises(AssertionError):audit_boundaries(self.out,self.meta)

    def test_mixture_cross_term(self):
        p=self.out/'mixture_summary.json'
        z=read(p)
        z['results']['gene']['risk__copy']['cov2']['cases'][0]['cross']+=.01
        save(p,z)
        with self.assertRaises(AssertionError):audit_mixture(self.out,self.meta)

    def test_profile_threshold(self):
        p=self.out/'profile_summary.json'
        a=read(p)
        a['passes']=not a['passes']
        save(p,a)
        with self.assertRaises(AssertionError):audit_profile(self.out,self.meta)

    def test_paired_table(self):
        p=self.out/'paired.csv'
        p.write_text('\n'.join(p.read_text().splitlines()[:-1])+'\n')
        with self.assertRaises(AssertionError):audit_contrasts(self.out)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    unittest.main()
