import argparse
import json
from pathlib import Path

import numpy as np

from local_encoding_check import representations, matrix, QUBITS


OUTPUT=Path(__file__).resolve().parents[1]/'results'/'energy'


def main(mode):
    if mode=='full':
        assert json.loads((OUTPUT/'flux_bound_smoke.json').read_text())['passed']
    pairs,physical,logical,code=representations()
    encoded=np.array([matrix(*term) for term in physical])
    other=np.linalg.eigh(np.eye(16)-code@code.conj().T)[1][:,-8:]
    parity=np.eye(16)[:,[index for index in range(16) if index.bit_count()%2==0]]
    generator=np.random.default_rng(1831)
    largest=0.
    ratios=[]
    for _ in range(3 if mode=='smoke' else 64):
        weights=generator.normal(size=len(pairs))
        physical_h=np.tensordot(weights,encoded,axes=1)/2
        for sign,frame in [(1,code),(-1,other)]:
            signed=weights.copy()
            signed[-4:]*=sign
            logical_h=np.tensordot(signed,logical,axes=1)/2
            residual=np.max(abs(np.linalg.eigvalsh(frame.conj().T@physical_h@frame)-np.linalg.eigvalsh(parity.conj().T@logical_h@parity)))
            largest=max(largest,residual)
            kernel=np.zeros((2*QUBITS,2*QUBITS))
            for (first,second),weight in zip(pairs,signed):
                kernel[first,second]=weight
                kernel[second,first]=-weight
            ratios.append(np.linalg.norm(kernel,2)/np.linalg.norm(abs(kernel),2))
    assert largest<2e-12 and max(ratios)<=1+2e-13
    (OUTPUT/f'flux_bound_{mode}.json').write_text(json.dumps(dict(mode=mode,passed=True,sectors=len(ratios),max_spectral_residual=largest,max_norm_ratio=max(ratios)),indent=2),encoding='utf8')
    print(mode,'signed sectors',len(ratios),'spectral difference',largest)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Check the signed Majorana spectrum in both physical loop sectors.')
    parser.add_argument('mode',choices=('smoke','full'))
    main(parser.parse_args().mode)
