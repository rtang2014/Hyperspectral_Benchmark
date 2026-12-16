"""Reproduce the 64-channel Indian Pine spectral sidecar from its source record."""
import argparse,hashlib,json,tempfile,urllib.request
from pathlib import Path
from selector_experiment import ROOT

def extract(path):
    expected=json.loads((ROOT/'spectral_metadata_sidecar.json').read_text())['IndianPine']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==expected['source_calibration_sha256']
    bands=[]
    for line in path.read_text().splitlines():
        fields=line.split()
        if len(fields)!=6:continue
        try:av,channel=int(fields[0]),int(fields[1]);v=[float(x) for x in fields[2:]]
        except ValueError:continue
        if channel<=64:bands.append({'channel_index':channel-1,'source_channel_one_based':channel,'AVIRIS_band':av,'center_wavelength_nm':v[0],'FWHM_nm':v[1],'center_uncertainty_nm':v[2],'FWHM_uncertainty_nm':v[3]})
    assert len(bands)==64 and bands==expected['bands']
    assert 'RV = (SDV-1000) / 500.' in path.read_text()
    assert 'W * cm^-2 * nm^-1 * sr^-1' in path.read_text()
    return {**expected,'bands':bands}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--calibration',type=Path);p.add_argument('--download',action='store_true');p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    if args.output.exists():p.error('Choose a new output path')
    with tempfile.TemporaryDirectory() as temp:
        path=args.calibration
        if path is None:
            if not args.download:p.error('Supply --calibration PATH or --download')
            record=json.loads((ROOT/'spectral_metadata_sidecar.json').read_text())['IndianPine'];path=Path(temp)/record['source_calibration_file'];urllib.request.urlretrieve(record['source_calibration_url'],path)
        with args.output.open('x') as f:json.dump(extract(path),f,indent=2)
        print(args.output)
