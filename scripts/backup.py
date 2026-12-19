"""Online consistent SQLite backup; configure RESTOCK_DB to match the server."""
import sys, pathlib,sqlite3
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from app.database import DB
if len(sys.argv)!=2:raise SystemExit('Usage: python scripts/backup.py backup-file.db')
target=pathlib.Path(sys.argv[1])
if target.exists() or not DB.exists():raise SystemExit('Destination exists or database not found')
target.parent.mkdir(parents=True,exist_ok=True)
with sqlite3.connect(DB) as src,sqlite3.connect(target) as dst:src.backup(dst)
print('Backup saved:',target)
