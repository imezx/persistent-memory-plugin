/**
 * @file storage/db.ts
 * SQLite storage layer using better-sqlite3 (native Node.js bindings).
 */

import * as path from "path";
import * as os from "os";
import * as fs from "fs";
import * as crypto from "crypto";
import Database from "better-sqlite3";
import {
  DB_FILENAME,
  MAX_MEMORIES_TOTAL,
  MAX_MEMORY_CONTENT_LENGTH,
  MAX_TAGS_PER_MEMORY,
  VALID_CATEGORIES,
  VALID_SCOPES,
  MAX_PROJECT_NAME_LENGTH,
} from "../constants";
import type { MemoryRecord, MemoryRow, MemoryStats } from "../types";
import type { MemoryCategory, MemoryScope } from "../constants";

const SCHEMA_VERSION = 2;

function defaultMemoryDir(): string {
  const home = os.homedir();
  const dir = path.join(home, ".lmstudio", "plugin-data", "persistent-memory");
  fs.mkdirSync(dir, { recursive: true });
  return dir;
}

function generateId(): string {
  return crypto.randomBytes(12).toString("base64url");
}

function rowToRecord(row: Record<string, unknown>): MemoryRecord {
  let tags: string[] = [];
  try {
    tags = JSON.parse(String(row.tags ?? "[]"));
  } catch {
    tags = [];
  }
  const cat = String(row.category ?? "note");
  const sc = String(row.scope ?? "global");
  return {
    id: String(row.id),
    content: String(row.content),
    category: (VALID_CATEGORIES.includes(cat as MemoryCategory)
      ? cat
      : "note") as MemoryCategory,
    tags,
    confidence: Number(row.confidence ?? 1),
    source: String(row.source ?? "user"),
    scope: (VALID_SCOPES.includes(sc as MemoryScope)
      ? sc
      : "global") as MemoryScope,
    project: row.project ? String(row.project) : null,
    createdAt: Number(row.created_at ?? 0),
    updatedAt: Number(row.updated_at ?? 0),
    lastAccessedAt: Number(row.last_accessed_at ?? 0),
    accessCount: Number(row.access_count ?? 0),
    supersedes: row.supersedes ? String(row.supersedes) : null,
  };
}

function escapeLike(input: string): string {
  return input.replace(/[%_\\]/g, (c) => `\\${c}`);
}

export class MemoryDatabase {
  private db!: Database.Database;
  private readonly dbPath: string;
  private readonly dbDir: string;
  private initialized = false;

  constructor(storagePath?: string) {
    this.dbDir = storagePath || defaultMemoryDir();
    fs.mkdirSync(this.dbDir, { recursive: true });
    this.dbPath = path.join(this.dbDir, DB_FILENAME);
  }

  /**
   * Opens (or creates) the database file and sets up the schema.
   */
  init(): void {
    if (this.initialized) return;
    this.db = new Database(this.dbPath);

    this.db.pragma("journal_mode = WAL");

    this.setupSchema();
    this.initialized = true;
  }

  private setupSchema(): void {
    // db.pragma() with { simple: true } returns the scalar value directly,
    // replacing the previous exec() + values[0][0] index chain.
    const currentVersion = this.db.pragma("user_version", {
      simple: true,
    }) as number;

    if (currentVersion < SCHEMA_VERSION) {
      this.migrate(currentVersion);
      // Setting a PRAGMA uses the assignment form (no { simple } option).
      this.db.pragma(`user_version = ${SCHEMA_VERSION}`);
    }

    // db.exec() accepts multi-statement DDL strings — appropriate for schema
    // setup where we don't need parameterization or result inspection.
    this.db.exec(`
      CREATE TABLE IF NOT EXISTS memories (
        id               TEXT PRIMARY KEY,
        content          TEXT NOT NULL,
        category         TEXT NOT NULL DEFAULT 'note',
        tags             TEXT NOT NULL DEFAULT '[]',
        confidence       REAL NOT NULL DEFAULT 1.0,
        source           TEXT NOT NULL DEFAULT 'user',
        scope            TEXT NOT NULL DEFAULT 'global',
        project          TEXT,
        created_at       INTEGER NOT NULL,
        updated_at       INTEGER NOT NULL,
        last_accessed_at INTEGER NOT NULL,
        access_count     INTEGER NOT NULL DEFAULT 0,
        supersedes       TEXT
      )
    `);

    this.db.exec("CREATE INDEX IF NOT EXISTS idx_cat ON memories(category)");
    this.db.exec(
      "CREATE INDEX IF NOT EXISTS idx_created ON memories(created_at)",
    );
    this.db.exec(
      "CREATE INDEX IF NOT EXISTS idx_accessed ON memories(last_accessed_at)",
    );
    this.db.exec("CREATE INDEX IF NOT EXISTS idx_scope ON memories(scope)");
    this.db.exec("CREATE INDEX IF NOT EXISTS idx_project ON memories(project)");
  }

  private migrate(oldVersion: number): void {
    if (oldVersion >= 1 && oldVersion < 2) {
      // ALTER TABLE fails if the column already exists (e.g. a partial prior
      // migration). Catch silently, same behaviour as the previous version.
      try {
        this.db
          .prepare(
            "ALTER TABLE memories ADD COLUMN scope TEXT NOT NULL DEFAULT 'global'",
          )
          .run();
        this.db
          .prepare("ALTER TABLE memories ADD COLUMN project TEXT")
          .run();
      } catch {
        // Column already present — nothing to do.
      }
    }
  }

  /** Execute a SELECT and return all matching rows as plain objects. */
  private query(
    sql: string,
    params: unknown[] = [],
  ): Record<string, unknown>[] {
    return this.db.prepare(sql).all(params) as Record<string, unknown>[];
  }

  /** Execute a single-row SELECT. Returns null when no row matches. */
  private queryOne(
    sql: string,
    params: unknown[] = [],
  ): Record<string, unknown> | null {
    // better-sqlite3's get() returns undefined (not null) on no match.
    const result = this.db.prepare(sql).get(params) as
      | Record<string, unknown>
      | undefined;
    return result ?? null;
  }

  /** Execute a write statement (INSERT / UPDATE / DELETE). */
  private exec(sql: string, params: unknown[] = []): void {
    this.db.prepare(sql).run(params);
  }

  store(
    content: string,
    category: MemoryCategory,
    tags: string[],
    confidence: number = 1.0,
    source: string = "user",
    supersedes?: string | null,
    scope: MemoryScope = "global",
    project?: string | null,
  ): string {
    if (content.length > MAX_MEMORY_CONTENT_LENGTH)
      content = content.slice(0, MAX_MEMORY_CONTENT_LENGTH);
    const safeTags = tags
      .slice(0, MAX_TAGS_PER_MEMORY)
      .map((t) => t.slice(0, 50).toLowerCase().trim())
      .filter(Boolean);
    const safeProject = project
      ? project.slice(0, MAX_PROJECT_NAME_LENGTH).trim()
      : null;
    const safeConfidence = Math.max(0, Math.min(1, confidence));
    const now = Date.now();
    const id = generateId();

    const countRow = this.queryOne("SELECT COUNT(*) as count FROM memories");
    if (countRow && Number(countRow.count) >= MAX_MEMORIES_TOTAL) {
      this.evictLeastValuable();
    }

    this.exec(
      `INSERT INTO memories (id,content,category,tags,confidence,source,scope,project,
        created_at,updated_at,last_accessed_at,access_count,supersedes)
       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)`,
      [
        id,
        content,
        category,
        JSON.stringify(safeTags),
        safeConfidence,
        source,
        scope,
        safeProject,
        now,
        now,
        now,
        0,
        supersedes ?? null,
      ],
    );
    return id;
  }

  getById(id: string): MemoryRecord | null {
    const row = this.queryOne("SELECT * FROM memories WHERE id = ?", [id]);
    return row ? rowToRecord(row) : null;
  }

  getByIds(ids: string[]): MemoryRecord[] {
    if (ids.length === 0) return [];
    const ph = ids.map(() => "?").join(",");
    return this.query(`SELECT * FROM memories WHERE id IN (${ph})`, ids).map(
      rowToRecord,
    );
  }

  getAll(limit: number = 100): MemoryRecord[] {
    return this.query(
      "SELECT * FROM memories ORDER BY last_accessed_at DESC LIMIT ?",
      [limit],
    ).map(rowToRecord);
  }

  getByCategory(category: MemoryCategory, limit: number = 50): MemoryRecord[] {
    return this.query(
      "SELECT * FROM memories WHERE category = ? ORDER BY last_accessed_at DESC LIMIT ?",
      [category, limit],
    ).map(rowToRecord);
  }

  getByTag(tag: string, limit: number = 50): MemoryRecord[] {
    const escaped = escapeLike(tag.toLowerCase().trim());
    return this.query(
      `SELECT * FROM memories WHERE tags LIKE ? ESCAPE '\\' ORDER BY last_accessed_at DESC LIMIT ?`,
      [`%"${escaped}"%`, limit],
    ).map(rowToRecord);
  }

  getByProject(project: string, limit: number = 50): MemoryRecord[] {
    return this.query(
      "SELECT * FROM memories WHERE project = ? ORDER BY last_accessed_at DESC LIMIT ?",
      [project.trim(), limit],
    ).map(rowToRecord);
  }

  getByScope(scope: MemoryScope, limit: number = 50): MemoryRecord[] {
    return this.query(
      "SELECT * FROM memories WHERE scope = ? ORDER BY last_accessed_at DESC LIMIT ?",
      [scope, limit],
    ).map(rowToRecord);
  }

  /**
   * Text search using LIKE as a fallback for the TF-IDF engine.
   * Note: better-sqlite3 fully supports FTS5 virtual tables, which would
   * give proper full-text search. That requires adding an FTS table and a
   * schema migration — left as a future improvement.
   */
  ftsSearch(query: string, limit: number = 20): MemoryRecord[] {
    const escaped = escapeLike(query);
    return this.query(
      `SELECT * FROM memories WHERE content LIKE ? ESCAPE '\\' ORDER BY last_accessed_at DESC LIMIT ?`,
      [`%${escaped}%`, limit],
    ).map(rowToRecord);
  }

  getRecent(limit: number = 10): MemoryRecord[] {
    return this.query(
      "SELECT * FROM memories ORDER BY created_at DESC LIMIT ?",
      [limit],
    ).map(rowToRecord);
  }

  touchAccess(id: string): void {
    this.exec(
      "UPDATE memories SET last_accessed_at = ?, access_count = access_count + 1 WHERE id = ?",
      [Date.now(), id],
    );
  }

  touchAccessBatch(ids: string[]): void {
    if (ids.length === 0) return;
    const now = Date.now();
    // prepare the statement once and reuse it inside the transaction.
    const updateStmt = this.db.prepare(
      "UPDATE memories SET last_accessed_at = ?, access_count = access_count + 1 WHERE id = ?",
    );
    // db.transaction() wraps the loop in a single SQLite transaction.
    // this fixes the missing-transaction bug from the review, previously a
    // crash mid-loop would partially flush access_counts to disk. its also
    // significantly faster: one fsync for N rows instead of N fsyncs.
    const runBatch = this.db.transaction((idList: string[]) => {
      for (const id of idList) {
        updateStmt.run(now, id);
      }
    });
    runBatch(ids);
  }

  update(
    id: string,
    content: string,
    confidence: number,
    tags: string[],
  ): boolean {
    const safeTags = tags
      .slice(0, MAX_TAGS_PER_MEMORY)
      .map((t) => t.slice(0, 50).toLowerCase().trim())
      .filter(Boolean);
    this.exec(
      "UPDATE memories SET content = ?, updated_at = ?, confidence = ?, tags = ? WHERE id = ?",
      [
        content.slice(0, MAX_MEMORY_CONTENT_LENGTH),
        Date.now(),
        Math.max(0, Math.min(1, confidence)),
        JSON.stringify(safeTags),
        id,
      ],
    );
    return this.getById(id) !== null;
  }

  delete(id: string): boolean {
    const existed = this.getById(id) !== null;
    if (existed) {
      this.exec("DELETE FROM memories WHERE id = ?", [id]);
    }
    return existed;
  }

  deleteByPattern(pattern: string): number {
    const escaped = escapeLike(pattern);
    // better-sqlite3's run() returns { changes, lastInsertRowid } directly,
    // so we no longer need two separate COUNT(*) queries around the DELETE.
    const info = this.db
      .prepare(`DELETE FROM memories WHERE content LIKE ? ESCAPE '\\'`)
      .run(`%${escaped}%`);
    return info.changes;
  }

  deleteAll(): number {
    const countRow = this.queryOne("SELECT COUNT(*) as count FROM memories");
    const count = Number(countRow?.count ?? 0);
    this.exec("DELETE FROM memories");
    return count;
  }

  getStats(): MemoryStats {
    const totalRow = this.queryOne("SELECT COUNT(*) as count FROM memories");
    const totalMemories = Number(totalRow?.count ?? 0);

    const catRows = this.query(
      "SELECT category, COUNT(*) as count FROM memories GROUP BY category",
    );
    const byCategory: Record<string, number> = {};
    for (const r of catRows) byCategory[String(r.category)] = Number(r.count);

    const oldest = this.queryOne(
      "SELECT content, created_at FROM memories ORDER BY created_at ASC LIMIT 1",
    );
    const newest = this.queryOne(
      "SELECT content, created_at FROM memories ORDER BY created_at DESC LIMIT 1",
    );
    const top = this.queryOne(
      "SELECT content, access_count FROM memories ORDER BY access_count DESC LIMIT 1",
    );

    let totalTags = 0;
    try {
      const tagRow = this.queryOne(
        "SELECT COUNT(DISTINCT value) as count FROM memories, json_each(memories.tags)",
      );
      totalTags = Number(tagRow?.count ?? 0);
    } catch {
      // json_each may not be available on all SQLite builds.
    }

    let dbSizeBytes = 0;
    try {
      dbSizeBytes = fs.statSync(this.dbPath).size;
    } catch {
      // File may not exist yet if the DB was never written to.
    }

    return {
      totalMemories,
      byCategory,
      oldestMemory: oldest
        ? new Date(Number(oldest.created_at)).toISOString()
        : null,
      newestMemory: newest
        ? new Date(Number(newest.created_at)).toISOString()
        : null,
      mostAccessed:
        top && Number(top.access_count) > 0
          ? {
            content: String(top.content),
            accessCount: Number(top.access_count),
          }
          : null,
      totalTags,
      dbSizeBytes,
    };
  }

  private evictLeastValuable(): void {
    const now = Date.now();
    const msInDay = 86400000.0;
    const victim = this.queryOne(
      `SELECT id FROM memories ORDER BY (
        (access_count * 1.0 / (access_count + 10)) * 0.3 +
        confidence * 0.3 +
        (1.0 / (1.0 + (? - last_accessed_at) / ?)) * 0.4
      ) ASC LIMIT 1`,
      [now, msInDay],
    );
    if (victim) {
      this.exec("DELETE FROM memories WHERE id = ?", [String(victim.id)]);
    }
  }

  close(): void {
    if (this.db) {
      // better-sqlite3 flushes outstanding WAL pages automatically on close.
      // so no manual persist() call needed.
      this.db.close();
    }
  }
}