// The Windows supervisor owns the stdin pipe. EOF also handles an interrupted launcher.
import process from 'node:process'
import { preview } from 'vite'

const server = await preview({
  preview: { host: '127.0.0.1', port: Number(process.argv[2]), strictPort: true, open: false },
})
process.stdin.once('end', () => {
  server.httpServer.close()
  server.httpServer.closeAllConnections()
})
process.stdin.resume()
