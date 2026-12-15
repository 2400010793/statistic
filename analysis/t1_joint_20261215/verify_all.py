"""Run the three offline audits and tamper tests from any working directory."""
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent

if __name__=='__main__':
    if not __debug__ or sys.flags.optimize:raise RuntimeError('Disable the -O option')
    if sys.version_info<(3,11):raise RuntimeError('Python 3.11+ is required for hashlib.file_digest')
    for rel in ['../t1_readiness_20261215/verify.py','../t1_clock_transfer_20261215/verify.py',
                'verify.py','verify_diagnostics.py','test_audits.py']:
        script=(HERE/rel).resolve()
        print('\nChecking',script.parent.name,script.name,flush=True)
        subprocess.run([sys.executable,'-B',str(script)],cwd=script.parent,check=True)
    print('All offline T1 audits passed. No official reevaluation or regeneration of private inputs.')
