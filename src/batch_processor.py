"""Batch processing for large document sets"""

class BatchProcessor:
    def __init__(self, batch_size=50):
        self.batch_size = batch_size
    
    def process_batches(self, documents):
        """Process documents in batches"""
        for i in range(0, len(documents), self.batch_size):
            batch = documents[i:i + self.batch_size]
            yield batch
