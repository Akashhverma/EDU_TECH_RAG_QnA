"""Quick test script to verify the QA system works."""
import sys
sys.path.insert(0, "d:/MUSIC N JOY/zWork/Study/Current_project/Edutech_QA")

print("Testing QA System initialization...")

try:
    from src.qa_chain import QASystem
    print("[OK] Imports successful")

    print("\nInitializing QA System...")
    qa = QASystem()
    print("[OK] QA System initialized successfully")

    print("\nTesting a question...")
    result = qa.ask("What is Newton's second law?")

    print(f"\n{'='*60}")
    print(f"QUESTION: What is Newton's second law?")
    print(f"{'='*60}")
    print(f"ANSWER: {result['answer']}")
    print(f"\nPROVIDER: {result['provider']}")
    print(f"SOURCES: {len(result['source_documents'])} documents retrieved")

    if result['source_documents']:
        print("\nRETRIEVED CONTEXT:")
        for i, doc in enumerate(result['source_documents'][:2], 1):
            print(f"\n{i}. [{doc.metadata.get('subject', 'N/A')}]")
            print(f"   Q: {doc.metadata.get('question', 'N/A')[:100]}")
            print(f"   A: {doc.metadata.get('answer', 'N/A')[:100]}...")

    print(f"\n{'='*60}")
    print("[OK] Test completed successfully!")

except Exception as e:
    print(f"\n[ERROR] {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
