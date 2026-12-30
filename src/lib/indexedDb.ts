import type {
  ConversationMeta,
  DownloadedModelMeta,
  GeneratedFile,
  MemoryEntry,
  MessageItem,
  RiaPictureSample,
} from './types';
import type { RiaBrainWeights } from './riaBrain';

const DB_NAME = 'ria_local_db';
const DB_VERSION = 3;

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains('conversations')) {
        db.createObjectStore('conversations', { keyPath: 'id' });
      }
      if (!db.objectStoreNames.contains('messages')) {
        const msgStore = db.createObjectStore('messages', { keyPath: 'id' });
        msgStore.createIndex('conversationId', 'conversationId', { unique: false });
      }
      if (!db.objectStoreNames.contains('memories')) {
        db.createObjectStore('memories', { keyPath: 'id' });
      }
      if (!db.objectStoreNames.contains('files')) {
        db.createObjectStore('files', { keyPath: 'id' });
      }
      if (!db.objectStoreNames.contains('brainCache')) {
        db.createObjectStore('brainCache', { keyPath: 'id' });
      }
      if (!db.objectStoreNames.contains('models')) {
        db.createObjectStore('models', { keyPath: 'version' });
      }
      if (!db.objectStoreNames.contains('modelMeta')) {
        db.createObjectStore('modelMeta', { keyPath: 'version' });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function putItem<T>(storeName: string, item: T): Promise<void> {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(storeName, 'readwrite');
    tx.objectStore(storeName).put(item);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

async function getAllItems<T>(storeName: string): Promise<T[]> {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(storeName, 'readonly');
    const req = tx.objectStore(storeName).getAll();
    req.onsuccess = () => resolve((req.result as T[]) || []);
    req.onerror = () => reject(req.error);
  });
}

async function deleteItem(storeName: string, id: string): Promise<void> {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(storeName, 'readwrite');
    tx.objectStore(storeName).delete(id);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

export const idbStore = {
  saveConversation: (c: ConversationMeta) => putItem('conversations', c),
  listConversations: async (): Promise<ConversationMeta[]> => {
    const items = await getAllItems<ConversationMeta>('conversations');
    return items.sort((a, b) => b.updatedAt - a.updatedAt);
  },
  deleteConversation: async (id: string) => {
    const db = await openDb();
    await deleteItem('conversations', id);
    const msgs = await idbStore.getMessagesByConversation(id);
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction('messages', 'readwrite');
      const store = tx.objectStore('messages');
      msgs.forEach((m) => store.delete(m.id));
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
    db.close();
  },
  saveMessage: (m: MessageItem) => putItem('messages', m),
  getMessagesByConversation: async (conversationId: string): Promise<MessageItem[]> => {
    const db = await openDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction('messages', 'readonly');
      const index = tx.objectStore('messages').index('conversationId');
      const req = index.getAll(conversationId);
      req.onsuccess = () => {
        const list = (req.result as MessageItem[]) || [];
        resolve(list.sort((a, b) => a.createdAt - b.createdAt));
      };
      req.onerror = () => reject(req.error);
    });
  },
  saveMemory: (m: MemoryEntry) => putItem('memories', m),
  listMemories: async (): Promise<MemoryEntry[]> => {
    const items = await getAllItems<MemoryEntry>('memories');
    return items.sort((a, b) => b.updatedAt - a.updatedAt);
  },
  deleteMemory: (id: string) => deleteItem('memories', id),
  saveFile: (f: GeneratedFile) => putItem('files', f),
  listFiles: async (): Promise<GeneratedFile[]> => {
    const items = await getAllItems<GeneratedFile>('files');
    return items.sort((a, b) => b.createdAt - a.createdAt);
  },
  deleteFile: (id: string) => deleteItem('files', id),

  // Legacy single-slot cache (kept for compatibility)
  saveBrain: (brain: RiaBrainWeights) => putItem('brainCache', { id: 'global', brain, savedAt: Date.now() }),
  loadBrain: async (): Promise<RiaBrainWeights | null> => {
    const db = await openDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction('brainCache', 'readonly');
      const req = tx.objectStore('brainCache').get('global');
      req.onsuccess = () => {
        const res = req.result as { brain?: RiaBrainWeights } | undefined;
        resolve(res?.brain || null);
      };
      req.onerror = () => reject(req.error);
    });
  },

  // Multi-version downloadable models (lazy-loaded on demand, lightweight metadata only at boot)
  saveModelVersion: async (
    brain: RiaBrainWeights,
    pictures: RiaPictureSample[] = []
  ): Promise<DownloadedModelMeta> => {
    const serialized = JSON.stringify({ brain, pictures });
    const sizeBytes = new Blob([serialized]).size;
    const meta: DownloadedModelMeta = {
      version: brain.version,
      architecture: brain.architecture,
      sizeBytes,
      parameterCount: brain.trainingStats.parameterCount,
      qaCount: brain.trainingStats.qaCount,
      vocabSize: brain.trainingStats.vocabSize,
      pictureCount: pictures.length,
      downloadedAt: Date.now(),
    };
    const db = await openDb();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(['models', 'modelMeta'], 'readwrite');
      tx.objectStore('models').put({ version: brain.version, brain, pictures });
      tx.objectStore('modelMeta').put(meta);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
    return meta;
  },
  listModelVersionsMeta: async (): Promise<DownloadedModelMeta[]> => {
    const items = await getAllItems<DownloadedModelMeta>('modelMeta');
    return items.sort((a, b) => b.downloadedAt - a.downloadedAt);
  },
  loadModelVersion: async (version: string): Promise<RiaBrainWeights | null> => {
    const bundle = await idbStore.loadModelBundle(version);
    return bundle?.brain || null;
  },
  loadModelBundle: async (
    version: string
  ): Promise<{ brain: RiaBrainWeights; pictures: RiaPictureSample[] } | null> => {
    const db = await openDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction('models', 'readonly');
      const req = tx.objectStore('models').get(version);
      req.onsuccess = () => {
        const res = req.result as { brain?: RiaBrainWeights; pictures?: RiaPictureSample[] } | undefined;
        if (!res?.brain) {
          resolve(null);
          return;
        }
        resolve({ brain: res.brain, pictures: Array.isArray(res.pictures) ? res.pictures : [] });
      };
      req.onerror = () => reject(req.error);
    });
  },
  deleteModelVersion: async (version: string): Promise<void> => {
    const db = await openDb();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(['models', 'modelMeta'], 'readwrite');
      tx.objectStore('models').delete(version);
      tx.objectStore('modelMeta').delete(version);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  },

  estimateUsageBytes: async (): Promise<number> => {
    if (navigator.storage?.estimate) {
      const est = await navigator.storage.estimate();
      return est.usage || 0;
    }
    return 0;
  },
};

