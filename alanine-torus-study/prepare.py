"""Download the version-pinned OpenMM test geometry; no trajectory is supplied."""
from pathlib import Path
from urllib.request import urlretrieve

SOURCE = 'https://raw.githubusercontent.com/openmm/openmm/8.4.0/wrappers/python/tests/systems/alanine-dipeptide-implicit.pdb'

def main():
    p = Path(__file__).parent / 'data' / 'alanine-dipeptide.pdb'
    p.parent.mkdir(exist_ok=True)
    if not p.exists():
        urlretrieve(SOURCE, p)
    print(p)

if __name__ == '__main__':
    main()
