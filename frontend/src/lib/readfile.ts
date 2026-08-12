/** Read a File into the `{filename, mime_type, data(base64)}` upload shape the API expects,
 *  with the "data:…;base64," prefix stripped. `mime` overrides the mime-type fallback — pass
 *  a smarter inference where the caller has one (browsers leave `file.type` blank for some
 *  extensions, notably .md). */
export function readFileAsUpload(
  file: File,
  mime?: string
): Promise<{ filename: string; mime_type: string; data: string }> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(reader.error);
    reader.onload = () => {
      const result = String(reader.result);
      // Strip the "data:<mime>;base64," prefix → raw base64 payload (a prefix-less result,
      // where indexOf returns -1, passes through whole).
      const comma = result.indexOf(",");
      resolve({
        filename: file.name,
        mime_type: mime ?? (file.type || "application/octet-stream"),
        data: result.slice(comma + 1),
      });
    };
    reader.readAsDataURL(file);
  });
}
