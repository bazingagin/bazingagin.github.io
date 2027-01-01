// Real gzip, from the browser's own CompressionStream (also present in Node 18+,
// which is how this is tested). No library, nothing estimated.

export function hasGzip(): boolean {
  return typeof CompressionStream !== 'undefined';
}

/** Size in bytes after gzip of a text (as UTF-8) or of raw bytes. */
export async function gzipSize(data: string | Uint8Array<ArrayBuffer>): Promise<number> {
  if (!hasGzip()) throw new Error('this browser has no built-in gzip (CompressionStream)');
  const stream = new Blob([data]).stream().pipeThrough(new CompressionStream('gzip'));
  return (await new Response(stream).arrayBuffer()).byteLength;
}
