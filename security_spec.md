# ria Security Specification (Phase 0)

## Data Invariants
1. Every document in `users`, `conversations`, `memories`, `apiKeys`, `usageLogs`, and `transactions` belongs exclusively to a single authenticated owner (`ownerId == request.auth.uid` or `uid == request.auth.uid`).
2. `messages` inside `/conversations/{conversationId}/messages/{messageId}` require parent conversation existence and ownership verified via `get()`.
3. `apiKeys` never store plaintext secret keys — only `keyPrefix` (<= 24 chars) and lowercase hex SHA-256 `keyHash`.
4. All `createdAt` fields are immutable and must equal `request.time` on creation; `updatedAt` must equal `request.time` on updates.
5. `transactions` with terminal status (`success` or `failed`) cannot be mutated by clients afterward.
6. Only verified emails (`request.auth.token.email_verified == true`) can perform write operations.
7. All document IDs match `^[a-zA-Z0-9_\-]+$` and are `<= 128` characters.
8. Every string field enforces strict `.size()` bounds synchronized verbatim with `firebase-blueprint.json`.

## Dirty Dozen Adversarial Payloads
1. Unauthenticated read of `/users/u1` -> DENIED
2. Cross-tenant `get` of `/users/victimUid` with email PII -> DENIED
3. Blanket `list` query on `/apiKeys` without `ownerId == request.auth.uid` -> DENIED
4. Shadow field injection `{ isAdmin: true }` on `/users/{uid}` create -> DENIED
5. Poisoned ID `/memories/<1500-char-junk>` -> DENIED
6. Owner spoofing `{ ownerId: "otherUser" }` on `/memories` create -> DENIED
7. Unverified email user writing to `/apiKeys` -> DENIED
8. Mutating immutable `keyHash` or `ownerId` on `/apiKeys/{id}` update -> DENIED
9. Updating a `transactions` doc whose status is already `success` -> DENIED
10. Injecting oversized 50KB `content` string into `/memories` -> DENIED
11. Forged client timestamp `createdAt` not matching `request.time` -> DENIED
12. Creating orphaned `/conversations/nonexistent/messages/m1` -> DENIED
