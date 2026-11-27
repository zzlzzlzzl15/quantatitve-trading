/**
 * vitest 全局 setup —— 修复 Node 内置 Web Storage 与 jsdom environment 的冲突。
 *
 * 背景: Node >= 22 内置了实验性 Web Storage (`--experimental-webstorage`),
 * 到 Node 25 已默认启用。它在 globalThis 上提供的 `localStorage` / `sessionStorage`
 * 只是一个残缺 stub —— `clear` / `getItem` / `setItem` 全是 undefined。
 *
 * 为什么 jsdom 没能替换掉它: vitest 的 jsdom environment 调 populateGlobal 时
 * 没有传 additionalKeys, 而 getWindowKeys 的过滤规则是
 *   `if (k in global) return keysArray.includes(k)`
 * `localStorage` 不在白名单 KEYS 里, 于是"global 上已存在"就把它整个过滤掉,
 * jsdom 的真实 Storage 永远不会被注入, globalThis.localStorage 仍是 Node 的残缺 stub,
 * 依赖 `localStorage.clear()` 的用例全部报
 * "TypeError: localStorage.clear is not a function"。
 *
 * 注意: populateGlobal 会执行 `global.window = global`, 所以
 * `globalThis.window.localStorage` 拿到的仍是那个 stub —— 真正的 jsdom 实现
 * 由 vitest 挂在 `globalThis.jsdom.window` 上, 必须从那里取。
 *
 * 这里用 getter 把 globalThis 上的存储转发到 jsdom 的完整实现;
 * 在 node environment (无 jsdom) 下直接跳过, 不影响纯逻辑用例。
 */
import { afterAll } from 'vitest'

type StorageName = 'localStorage' | 'sessionStorage'

const originals = new Map<string, PropertyDescriptor | undefined>()

function resolveJsdomStorage(name: StorageName): Storage | undefined {
  const g = globalThis as unknown as {
    jsdom?: { window?: Record<string, unknown> }
    window?: Record<string, unknown>
  }
  // vitest 显式把 jsdom window 挂在 globalThis.jsdom 上 —— 这才是真实实现所在。
  const fromJsdom = g.jsdom?.window?.[name]
  if (fromJsdom) return fromJsdom as Storage
  const fromWindow = g.window?.[name]
  if (fromWindow) return fromWindow as Storage
  return undefined
}

function bindStorage(name: StorageName): void {
  const impl = resolveJsdomStorage(name)
  if (!impl) return
  const g = globalThis as unknown as Record<string, unknown>
  const current = g[name]
  // 已经是 jsdom 的完整实现就不动。
  if (current === impl) return
  if (!originals.has(name)) {
    originals.set(name, Object.getOwnPropertyDescriptor(globalThis, name))
  }
  Object.defineProperty(globalThis, name, {
    get: () => impl,
    configurable: true,
    enumerable: true,
  })
}

bindStorage('localStorage')
bindStorage('sessionStorage')

// teardown 时 vitest 不会还原我们覆盖的属性 (localStorage 不在它的 KEYS 白名单里),
// 显式还原, 避免影响同一 worker 后续的测试文件。
afterAll(() => {
  for (const [name, descriptor] of originals) {
    if (descriptor) Object.defineProperty(globalThis, name, descriptor)
    else delete (globalThis as unknown as Record<string, unknown>)[name]
  }
  originals.clear()
})
