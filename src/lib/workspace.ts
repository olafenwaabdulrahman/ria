// Real client-side Google Workspace REST helpers (uses in-memory OAuth token only).

export const WORKSPACE_SCOPES = {
  gmailRead: 'https://www.googleapis.com/auth/gmail.readonly',
  driveRead: 'https://www.googleapis.com/auth/drive.readonly',
  contactsRead: 'https://www.googleapis.com/auth/contacts.readonly',
};

export interface GmailSummary {
  id: string;
  subject: string;
  from: string;
  snippet: string;
  date: string;
}

export interface DriveFileSummary {
  id: string;
  name: string;
  mimeType: string;
  modifiedTime: string;
  webViewLink?: string;
}

export interface ContactSummary {
  resourceName: string;
  name: string;
  email: string;
  phone: string;
}

export async function fetchGmailMessages(accessToken: string, maxResults = 10): Promise<GmailSummary[]> {
  const listRes = await fetch(
    `https://gmail.googleapis.com/gmail/v1/users/me/messages?maxResults=${maxResults}`,
    { headers: { Authorization: `Bearer ${accessToken}` } }
  );
  if (!listRes.ok) {
    throw new Error(`Gmail API returned HTTP ${listRes.status}`);
  }
  const listJson = (await listRes.json()) as { messages?: Array<{ id: string }> };
  const ids = (listJson.messages || []).slice(0, maxResults);

  const results: GmailSummary[] = [];
  for (const item of ids) {
    const msgRes = await fetch(
      `https://gmail.googleapis.com/gmail/v1/users/me/messages/${item.id}?format=metadata&metadataHeaders=Subject&metadataHeaders=From&metadataHeaders=Date`,
      { headers: { Authorization: `Bearer ${accessToken}` } }
    );
    if (!msgRes.ok) continue;
    const msg = (await msgRes.json()) as {
      id: string;
      snippet?: string;
      payload?: { headers?: Array<{ name: string; value: string }> };
    };
    const headers = msg.payload?.headers || [];
    const getH = (n: string) => headers.find((h) => h.name.toLowerCase() === n.toLowerCase())?.value || '';
    results.push({
      id: msg.id,
      subject: getH('Subject') || '(No subject)',
      from: getH('From') || 'Unknown sender',
      date: getH('Date'),
      snippet: msg.snippet || '',
    });
  }
  return results;
}

export async function fetchDriveFiles(accessToken: string, pageSize = 15): Promise<DriveFileSummary[]> {
  const res = await fetch(
    `https://www.googleapis.com/drive/v3/files?pageSize=${pageSize}&fields=files(id,name,mimeType,modifiedTime,webViewLink)&orderBy=modifiedTime desc`,
    { headers: { Authorization: `Bearer ${accessToken}` } }
  );
  if (!res.ok) {
    throw new Error(`Drive API returned HTTP ${res.status}`);
  }
  const json = (await res.json()) as { files?: DriveFileSummary[] };
  return json.files || [];
}

export async function fetchGoogleContacts(accessToken: string, pageSize = 20): Promise<ContactSummary[]> {
  const res = await fetch(
    `https://people.googleapis.com/v1/people/me/connections?pageSize=${pageSize}&personFields=names,emailAddresses,phoneNumbers`,
    { headers: { Authorization: `Bearer ${accessToken}` } }
  );
  if (!res.ok) {
    throw new Error(`Contacts API returned HTTP ${res.status}`);
  }
  const json = (await res.json()) as {
    connections?: Array<{
      resourceName: string;
      names?: Array<{ displayName?: string }>;
      emailAddresses?: Array<{ value?: string }>;
      phoneNumbers?: Array<{ value?: string }>;
    }>;
  };
  return (json.connections || []).map((c) => ({
    resourceName: c.resourceName,
    name: c.names?.[0]?.displayName || 'Unnamed contact',
    email: c.emailAddresses?.[0]?.value || '',
    phone: c.phoneNumbers?.[0]?.value || '',
  }));
}
