"""
Database Cleanup Script untuk CoachMind AI
Gunakan script ini untuk maintenance database secara manual
"""

from app import app
from models.database import db, Analysis, delete_all_analyses, clear_database_completely
from datetime import datetime, timedelta
import os

def show_stats():
    """Show current database statistics"""
    with app.app_context():
        total = Analysis.query.count()
        images = Analysis.query.filter_by(file_type='image').count()
        videos = Analysis.query.filter_by(file_type='video').count()
        
        print("\n" + "="*50)
        print("📊 DATABASE STATISTICS")
        print("="*50)
        print(f"Total Analyses: {total}")
        print(f"  - Images: {images}")
        print(f"  - Videos: {videos}")
        
        if total > 0:
            oldest = Analysis.query.order_by(Analysis.created_at.asc()).first()
            newest = Analysis.query.order_by(Analysis.created_at.desc()).first()
            print(f"\nOldest: {oldest.created_at.strftime('%Y-%m-%d %H:%M')}")
            print(f"Newest: {newest.created_at.strftime('%Y-%m-%d %H:%M')}")
        
        print("="*50 + "\n")


def delete_old(days=7):
    """Delete analyses older than N days"""
    with app.app_context():
        cutoff = datetime.utcnow() - timedelta(days=days)
        old = Analysis.query.filter(Analysis.created_at < cutoff).all()
        
        if not old:
            print(f"✓ No analyses older than {days} days found")
            return
        
        print(f"\n⚠️  Found {len(old)} analyses older than {days} days:")
        for a in old[:5]:  # Show first 5
            print(f"  - {a.filename} ({a.created_at.strftime('%Y-%m-%d')})")
        if len(old) > 5:
            print(f"  ... and {len(old)-5} more")
        
        confirm = input(f"\nDelete {len(old)} old analyses? (type YES): ")
        if confirm == "YES":
            for analysis in old:
                try:
                    if os.path.exists(analysis.input_path):
                        os.remove(analysis.input_path)
                    if os.path.exists(analysis.output_path):
                        os.remove(analysis.output_path)
                except:
                    pass
                db.session.delete(analysis)
            
            db.session.commit()
            print(f"✓ Deleted {len(old)} analyses")
        else:
            print("❌ Cancelled")


def delete_all():
    """Delete ALL analyses"""
    with app.app_context():
        count = Analysis.query.count()
        
        if count == 0:
            print("✓ Database already empty")
            return
        
        print(f"\n⚠️  WARNING: This will delete ALL {count} analyses!")
        confirm1 = input("Are you sure? (type YES): ")
        if confirm1 != "YES":
            print("❌ Cancelled")
            return
        
        confirm2 = input("Really delete EVERYTHING? (type DELETE): ")
        if confirm2 != "DELETE":
            print("❌ Cancelled")
            return
        
        deleted = delete_all_analyses()
        print(f"✓ Deleted {deleted} analyses")


def clear_everything():
    """Nuclear option: Drop and recreate database"""
    with app.app_context():
        print("\n⚠️  NUCLEAR OPTION: This will drop ALL tables!")
        confirm = input("Type 'NUKE' to confirm: ")
        if confirm != "NUKE":
            print("❌ Cancelled")
            return
        
        clear_database_completely()
        print("✓ Database cleared and recreated")


def main():
    """Main menu"""
    while True:
        print("\n" + "="*50)
        print("🗄️  COACHMIND DATABASE CLEANUP")
        print("="*50)
        print("1. Show Statistics")
        print("2. Delete Old Analyses (7 days)")
        print("3. Delete Old Analyses (30 days)")
        print("4. Delete ALL Analyses")
        print("5. Clear Database Completely (NUCLEAR)")
        print("0. Exit")
        print("="*50)
        
        choice = input("\nSelect option: ")
        
        if choice == '0':
            print("👋 Goodbye!")
            break
        elif choice == '1':
            show_stats()
        elif choice == '2':
            delete_old(days=7)
        elif choice == '3':
            delete_old(days=30)
        elif choice == '4':
            delete_all()
        elif choice == '5':
            clear_everything()
        else:
            print("❌ Invalid option")


if __name__ == '__main__':
    main()
