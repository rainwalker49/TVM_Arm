# C++ shared_ptr 使用指南与常见陷阱

## 📋 目录
1. [核心概念](#核心概念)
2. [使用注意事项](#使用注意事项)
3. [常见问题与陷阱](#常见问题与陷阱)
4. [最佳实践](#最佳实践)
5. [面试高频问题](#面试高频问题)

---

## 🎯 核心概念

### shared_ptr 是什么？
```cpp
// 共享所有权的智能指针，使用引用计数管理对象生命周期
std::shared_ptr<int> p1 = std::make_shared<int>(42);  // 引用计数 = 1
std::shared_ptr<int> p2 = p1;                         // 引用计数 = 2
// 当引用计数归零时，自动删除对象
```

### 内部结构
```
shared_ptr 包含两个指针：
1. 指向实际对象的指针
2. 指向控制块的指针（包含引用计数、删除器等）

Memory Layout:
┌─────────────────┐
│  shared_ptr<T>  │
├─────────────────┤
│ T* ptr          │──────────────┐
│ ControlBlock*   │─────┐        │
└─────────────────┘     │        │
                        ↓        ↓
              ┌──────────────┐  ┌────────┐
              │ ControlBlock │  │ Object │
              ├──────────────┤  └────────┘
              │ ref_count    │
              │ weak_count   │
              │ deleter      │
              └──────────────┘
```

---

## ⚠️ 使用注意事项

### 1️⃣ **避免循环引用导致内存泄漏**

这是 **最常见、最严重** 的问题！

#### ❌ 错误示例：父子相互持有
```cpp
class Child;
class Parent {
public:
    std::shared_ptr<Child> child;  // 父持有子
    ~Parent() { std::cout << "Parent destroyed\n"; }
};

class Child {
public:
    std::shared_ptr<Parent> parent;  // 子持有父 - 循环引用！
    ~Child() { std::cout << "Child destroyed\n"; }
};

void memory_leak_example() {
    auto parent = std::make_shared<Parent>();
    auto child = std::make_shared<Child>();
    
    parent->child = child;    // parent->child 引用计数 = 2
    child->parent = parent;   // parent 引用计数 = 2
    
    // 函数结束时：
    // parent 的局部引用被释放，但引用计数还是 1（被 child->parent 持有）
    // child 的局部引用被释放，但引用计数还是 1（被 parent->child 持有）
    // 结果：两个对象都不会被销毁！内存泄漏！
}
// 输出：什么都不会打印，两个析构函数都不会被调用
```

#### ✅ 正确方案：使用 weak_ptr 打破循环
```cpp
class Child;
class Parent {
public:
    std::shared_ptr<Child> child;  // 父持有子（强引用）
    ~Parent() { std::cout << "Parent destroyed\n"; }
};

class Child {
public:
    std::weak_ptr<Parent> parent;  // 子持有父（弱引用，不增加引用计数）
    ~Child() { std::cout << "Child destroyed\n"; }
    
    void accessParent() {
        if (auto p = parent.lock()) {  // 尝试提升为 shared_ptr
            std::cout << "Parent is alive\n";
        } else {
            std::cout << "Parent is dead\n";
        }
    }
};

void correct_example() {
    auto parent = std::make_shared<Parent>();
    auto child = std::make_shared<Child>();
    
    parent->child = child;
    child->parent = parent;  // weak_ptr 不增加引用计数
    
    // 函数结束时：
    // parent 引用计数 = 1 → 0（被释放）
    // child 引用计数 = 1（被 parent->child 持有）→ parent 销毁后变 0
}
// 输出：
// Parent destroyed
// Child destroyed
```

#### 🎯 循环引用规则
```
判断谁应该用 weak_ptr：
1. 父子关系：父用 shared_ptr，子用 weak_ptr
2. 观察者模式：Observable 用 weak_ptr 持有 Observer
3. 缓存系统：Cache 用 weak_ptr 持有对象
4. 回调场景：回调函数用 weak_ptr 捕获对象

核心原则：明确所有权关系
- 拥有者使用 shared_ptr（负责管理生命周期）
- 观察者使用 weak_ptr（不负责生命周期）
```

---

### 2️⃣ **不要用同一个裸指针初始化多个 shared_ptr**

#### ❌ 错误示例：双重释放
```cpp
void double_free_bug() {
    int* raw = new int(42);
    
    std::shared_ptr<int> p1(raw);  // p1 管理 raw，引用计数 = 1
    std::shared_ptr<int> p2(raw);  // p2 也管理 raw，引用计数 = 1（独立的！）
    
    // 问题：p1 和 p2 各自维护独立的控制块
    // p1 的控制块认为只有它在管理 raw
    // p2 的控制块也认为只有它在管理 raw
    
}  // 函数结束：p1 析构，删除 raw；p2 析构，再次删除 raw → 崩溃！
```

**为什么会这样？**
```
每次用裸指针构造 shared_ptr，都会创建一个新的控制块：

p1: ptr = raw ──→ ControlBlock1 { ref_count: 1 } ──→ Object(42)
                                                        ↑
p2: ptr = raw ──→ ControlBlock2 { ref_count: 1 } ──────┘

两个控制块都认为自己独占对象，都会尝试删除！
```

#### ✅ 正确方案
```cpp
void correct_sharing() {
    // 方案 1：使用 make_shared（推荐）
    auto p1 = std::make_shared<int>(42);
    auto p2 = p1;  // 拷贝，共享同一个控制块，引用计数 = 2
    
    // 方案 2：从已有的 shared_ptr 拷贝
    int* raw = new int(42);
    std::shared_ptr<int> p1(raw);
    std::shared_ptr<int> p2 = p1;  // 正确
    
    // 方案 3：避免使用裸指针
    std::shared_ptr<int> p1(new int(42));
    // 不再暴露裸指针给外部
}
```

---

### 3️⃣ **避免从 this 指针直接创建 shared_ptr**

#### ❌ 错误示例
```cpp
class MyClass {
public:
    std::shared_ptr<MyClass> getShared() {
        return std::shared_ptr<MyClass>(this);  // 危险！
    }
};

void dangerous_usage() {
    auto obj1 = std::make_shared<MyClass>();     // 控制块 A
    auto obj2 = obj1->getShared();               // 控制块 B（新建！）
    
    // obj1 和 obj2 指向同一个对象，但有两个独立的控制块
    // 双重释放！
}
```

#### ✅ 正确方案：enable_shared_from_this
```cpp
class MyClass : public std::enable_shared_from_this<MyClass> {
public:
    std::shared_ptr<MyClass> getShared() {
        return shared_from_this();  // 安全：使用已有的控制块
    }
    
    void registerCallback() {
        // 在回调中使用 weak_ptr，避免延长生命周期
        auto weak_this = weak_from_this();
        
        some_async_operation([weak_this]() {
            if (auto self = weak_this.lock()) {
                self->doSomething();  // 对象还活着
            }
        });
    }
};

// 使用
auto obj = std::make_shared<MyClass>();  // 必须用 make_shared 或 shared_ptr 构造
auto ptr = obj->getShared();             // 正确，共享控制块
```

**注意事项**：
```cpp
// ❌ 错误：不能在构造函数中调用 shared_from_this
class Bad : public std::enable_shared_from_this<Bad> {
public:
    Bad() {
        auto self = shared_from_this();  // 运行时错误！
        // 原因：此时控制块还未创建
    }
};

// ✅ 正确：在构造后调用
class Good : public std::enable_shared_from_this<Good> {
public:
    static std::shared_ptr<Good> create() {
        auto obj = std::make_shared<Good>();
        obj->init();  // 构造后初始化
        return obj;
    }
    
private:
    Good() = default;
    
    void init() {
        auto self = shared_from_this();  // 正确
        // 初始化逻辑...
    }
};
```

---

### 4️⃣ **注意线程安全性**

#### 引用计数操作是线程安全的
```cpp
std::shared_ptr<int> global_ptr = std::make_shared<int>(42);

// ✅ 安全：拷贝 shared_ptr（引用计数原子操作）
void thread1() {
    auto local = global_ptr;  // 引用计数原子递增
}

void thread2() {
    auto local = global_ptr;  // 引用计数原子递增
}
```

#### 但指向的对象不是线程安全的
```cpp
std::shared_ptr<std::vector<int>> shared_vec = 
    std::make_shared<std::vector<int>>();

// ❌ 不安全：多线程修改共享对象
void thread1() {
    shared_vec->push_back(1);  // 竞态条件！
}

void thread2() {
    shared_vec->push_back(2);  // 竞态条件！
}

// ✅ 安全方案：加锁
std::mutex mtx;

void thread1_safe() {
    std::lock_guard<std::mutex> lock(mtx);
    shared_vec->push_back(1);
}

void thread2_safe() {
    std::lock_guard<std::mutex> lock(mtx);
    shared_vec->push_back(2);
}
```

#### shared_ptr 本身的修改也需要同步
```cpp
std::shared_ptr<int> global_ptr;

// ❌ 不安全：多线程赋值
void thread1() {
    global_ptr = std::make_shared<int>(1);  // 修改 global_ptr 本身
}

void thread2() {
    global_ptr = std::make_shared<int>(2);  // 竞态条件！
}

// ✅ 安全方案：原子操作或锁
std::atomic<std::shared_ptr<int>> atomic_ptr;  // C++20

void thread1_safe() {
    atomic_ptr.store(std::make_shared<int>(1));
}

// 或使用互斥锁
std::mutex mtx;
std::shared_ptr<int> protected_ptr;

void thread2_safe() {
    std::lock_guard<std::mutex> lock(mtx);
    protected_ptr = std::make_shared<int>(2);
}
```

---

### 5️⃣ **优先使用 make_shared**

#### 性能差异
```cpp
// ❌ 两次内存分配
std::shared_ptr<MyClass> p1(new MyClass());
// 分配 1: new MyClass() → 对象内存
// 分配 2: shared_ptr 构造 → 控制块内存

// ✅ 一次内存分配（推荐）
auto p2 = std::make_shared<MyClass>();
// 一次分配：对象 + 控制块在连续内存中

Memory Layout:
p1: ┌──────────┐        ┌─────────────┐
    │ Object   │        │ ControlBlock│
    └──────────┘        └─────────────┘
       (heap 1)            (heap 2)

p2: ┌──────────┬─────────────┐
    │ Object   │ ControlBlock│
    └──────────┴─────────────┘
           (heap 1 - 连续)
```

**优势**：
1. 性能更好（一次分配、一次释放）
2. 缓存友好（对象和控制块相邻）
3. 异常安全

#### 例外情况：不能使用 make_shared
```cpp
// 1. 自定义删除器
std::shared_ptr<FILE> file(
    fopen("data.txt", "r"),
    [](FILE* f) { 
        if (f) fclose(f); 
    }
);

// 2. 需要使用非公开构造函数
class Private {
    Private(int x) {}  // 私有构造函数
    friend class Factory;
};

// make_shared 无法访问私有构造函数
// 需要用其他方式构造

// 3. 对象很大且可能有 weak_ptr 引用时
// make_shared 会导致对象和控制块绑定，
// 即使对象被销毁，如果还有 weak_ptr，内存也不会释放
struct HugeObject {
    char data[1024 * 1024 * 100];  // 100MB
};

auto p = std::make_shared<HugeObject>();
std::weak_ptr<HugeObject> wp = p;
p.reset();  // 对象销毁，但 100MB 内存不会释放（控制块还在）

// 解决方案：使用 new
std::shared_ptr<HugeObject> p2(new HugeObject());
// 对象和控制块分离，p2.reset() 后对象内存立即释放
```

---

### 6️⃣ **数组的特殊处理**

#### C++17 之前
```cpp
// ❌ 错误：默认删除器调用 delete，而不是 delete[]
std::shared_ptr<int> arr1(new int[10]);  // 内存泄漏！

// ✅ 正确：自定义删除器
std::shared_ptr<int> arr2(new int[10], 
                           [](int* p) { delete[] p; });

// 或使用 default_delete
std::shared_ptr<int> arr3(new int[10], 
                           std::default_delete<int[]>());
```

#### C++17 及以后
```cpp
// ✅ 支持数组特化
std::shared_ptr<int[]> arr(new int[10]);  // 自动调用 delete[]

// 访问元素
arr[0] = 1;
arr[9] = 10;
```

#### C++20
```cpp
// ✅ make_shared 支持数组
auto arr = std::make_shared<int[]>(10);  // 分配并零初始化

auto arr2 = std::make_shared<int[]>(10, 42);  // 用 42 初始化所有元素
```

---

## 🐛 常见问题与陷阱

### 问题 1: 忘记检查 weak_ptr 是否有效

```cpp
class Resource {
public:
    void use() { std::cout << "Using resource\n"; }
};

std::weak_ptr<Resource> weak_res;

void setup() {
    auto res = std::make_shared<Resource>();
    weak_res = res;
}  // res 销毁

void buggy_usage() {
    auto res = weak_res.lock();
    res->use();  // ❌ res 可能为空！崩溃
}

void correct_usage() {
    if (auto res = weak_res.lock()) {  // ✅ 先检查
        res->use();
    } else {
        std::cout << "Resource expired\n";
    }
}
```

---

### 问题 2: 性能开销（频繁拷贝）

```cpp
// ❌ 性能问题：每次调用都拷贝 shared_ptr（原子操作）
void process(std::shared_ptr<BigData> data) {
    // 引用计数 +1 (原子操作)
    data->doSomething();
    // 引用计数 -1 (原子操作)
}

// 高频调用
for (int i = 0; i < 1000000; i++) {
    process(big_data);  // 200万次原子操作！
}

// ✅ 优化：不需要所有权时用引用
void process_optimized(const BigData& data) {
    data.doSomething();  // 无开销
}

for (int i = 0; i < 1000000; i++) {
    process_optimized(*big_data);
}

// 或者传递 const shared_ptr&（保留智能指针语义）
void process_ref(const std::shared_ptr<BigData>& data) {
    data->doSomething();  // 无引用计数操作
}
```

**性能对比**：
```
传值 shared_ptr:    ~50ns/call  (原子操作)
传引用 shared_ptr:  ~5ns/call   (无原子操作)
传裸引用:           ~2ns/call   (无任何开销)
```

---

### 问题 3: 自定义删除器导致的类型差异误解

```cpp
// shared_ptr 的删除器不是模板参数（与 unique_ptr 不同）
auto p1 = std::make_shared<int>(42);
std::shared_ptr<int> p2(new int(42), [](int* p) { delete p; });

// p1 和 p2 类型相同！都是 std::shared_ptr<int>
static_assert(std::is_same_v<decltype(p1), decltype(p2)>);  // true

// 对比 unique_ptr：删除器是模板参数
std::unique_ptr<int> u1(new int(42));
std::unique_ptr<int, std::function<void(int*)>> u2(
    new int(42), 
    [](int* p) { delete p; }
);

// u1 和 u2 类型不同！
static_assert(!std::is_same_v<decltype(u1), decltype(u2)>);  // false
```

---

### 问题 4: 控制块开销

```cpp
struct Small {
    int x;  // 4 bytes
};

// shared_ptr 额外开销：
sizeof(std::shared_ptr<Small>);  // 16 bytes (两个指针)
// + 控制块: 约 24-32 bytes (引用计数、weak计数、虚表、删除器)

// 总开销：40-48 bytes，而对象本身只有 4 bytes！
// 对于小对象，开销比例很高

// 解决方案：
// 1. 批量存储小对象
std::shared_ptr<std::vector<Small>> batch = 
    std::make_shared<std::vector<Small>>(1000);

// 2. 使用值语义
std::vector<Small> values(1000);  // 无额外开销
```

---

### 问题 5: 延迟释放问题

```cpp
class HeavyResource {
    char data[1024 * 1024 * 100];  // 100 MB
public:
    ~HeavyResource() {
        std::cout << "Resource freed\n";
    }
};

void delayed_free_problem() {
    auto res = std::make_shared<HeavyResource>();
    std::weak_ptr<HeavyResource> weak = res;
    
    res.reset();  // 期望立即释放 100MB
    // 但如果用了 make_shared，对象和控制块是一整块内存
    // weak_ptr 存在 → 控制块不能释放 → 整块内存不能释放
    // 即使对象析构了，内存还占用着
    
    std::cout << "Resource reset\n";
    // 输出：
    // Resource freed  (对象析构)
    // Resource reset
    // 但内存还没释放！
}

// 解决方案：分离分配
void separate_allocation() {
    std::shared_ptr<HeavyResource> res(new HeavyResource());
    std::weak_ptr<HeavyResource> weak = res;
    
    res.reset();  // 对象内存立即释放（100MB）
                  // 只保留控制块（~32 bytes）
}
```

---

## ✅ 最佳实践

### 1. 优先级选择
```cpp
// 决策树：选择哪种智能指针？

1. 不需要共享所有权？
   → 使用 std::unique_ptr

2. 需要共享所有权？
   → 使用 std::shared_ptr

3. 只需要观察对象，不拥有？
   → 使用 std::weak_ptr

4. 函数参数不需要管理生命周期？
   → 使用裸引用/裸指针
```

### 2. 函数参数传递规则
```cpp
// ✅ 推荐：不涉及所有权时用引用
void process(const MyClass& obj);

// ✅ 需要共享所有权（函数内保存）
void store(std::shared_ptr<MyClass> obj);

// ✅ 可能共享所有权（条件保存）
void maybe_store(std::shared_ptr<MyClass> obj);

// ✅ 不拷贝，但需要智能指针的其他功能
void observe(const std::shared_ptr<MyClass>& obj);

// ❌ 避免：不必要的拷贝
void waste(std::shared_ptr<MyClass> obj);  // 如果函数内不保存，就是浪费
```

### 3. 返回值规则
```cpp
// ✅ 工厂函数：返回 shared_ptr
std::shared_ptr<MyClass> createObject() {
    return std::make_shared<MyClass>();
}

// ✅ 查询函数：返回 weak_ptr
std::weak_ptr<MyClass> findObject(int id);

// ❌ 避免：返回 unique_ptr 后转换
// 因为丧失了 unique_ptr 的性能优势
std::shared_ptr<MyClass> badFactory() {
    auto unique = std::make_unique<MyClass>();
    return std::move(unique);  // 转换为 shared_ptr
}
```

### 4. 异常安全
```cpp
// ❌ 不安全：可能泄漏
void unsafe(std::shared_ptr<A> a, std::shared_ptr<B> b);

unsafe(
    std::shared_ptr<A>(new A()),  // 可能先执行
    std::shared_ptr<B>(new B())   // 如果这里抛异常，A 泄漏
);

// ✅ 安全：使用 make_shared
unsafe(
    std::make_shared<A>(),
    std::make_shared<B>()  // 即使抛异常，A 也会被清理
);
```

### 5. 与容器使用
```cpp
// ✅ 存储 shared_ptr（共享所有权）
std::vector<std::shared_ptr<Widget>> widgets;

// ✅ 存储 weak_ptr（观察者模式、缓存）
std::vector<std::weak_ptr<Widget>> observers;

// 定期清理失效的 weak_ptr
observers.erase(
    std::remove_if(observers.begin(), observers.end(),
        [](const auto& wp) { return wp.expired(); }),
    observers.end()
);
```

---

## 🎓 面试高频问题

### Q1: shared_ptr 和 unique_ptr 的区别？

| 特性 | shared_ptr | unique_ptr |
|-----|-----------|-----------|
| 所有权 | 共享（多个指针可拥有） | 独占（只能一个指针拥有） |
| 引用计数 | 有（原子操作） | 无 |
| 开销 | 较大（16 bytes + 控制块） | 较小（8 bytes，与裸指针相同） |
| 拷贝 | 支持 | 不支持（只能移动） |
| 线程安全 | 引用计数线程安全 | 无关（独占） |
| 删除器 | 运行时多态（不影响类型） | 编译时多态（影响类型） |
| 性能 | 较慢（原子操作） | 接近裸指针 |

**使用建议**：默认使用 `unique_ptr`，需要共享时才用 `shared_ptr`

---

### Q2: shared_ptr 如何实现线程安全？

```cpp
// 引用计数的原子操作
class ControlBlock {
    std::atomic<int> ref_count;   // 原子引用计数
    std::atomic<int> weak_count;  // 原子弱引用计数
    
    void add_ref() {
        ref_count.fetch_add(1, std::memory_order_relaxed);
    }
    
    void release() {
        if (ref_count.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            delete_object();
            if (weak_count.load(std::memory_order_acquire) == 0) {
                delete this;
            }
        }
    }
};

// 线程安全保证：
// 1. ✅ 拷贝 shared_ptr（引用计数递增）- 线程安全
// 2. ✅ 销毁 shared_ptr（引用计数递减）- 线程安全
// 3. ❌ 修改 shared_ptr 指向的对象 - 需要额外同步
// 4. ❌ 修改 shared_ptr 变量本身（赋值）- 需要额外同步
```

---

### Q3: make_shared 和 new 的区别？

```cpp
// 1. 内存分配次数
auto p1 = std::make_shared<T>();     // 1 次分配
std::shared_ptr<T> p2(new T());      // 2 次分配

// 2. 异常安全
func(std::shared_ptr<T>(new T()), throw_exception());  // 可能泄漏
func(std::make_shared<T>(), throw_exception());        // 安全

// 3. 控制块位置
make_shared: [Object | ControlBlock] (连续)
new:         [Object] ... [ControlBlock] (分离)

// 4. weak_ptr 的影响
auto p = std::make_shared<HugeObject>();
std::weak_ptr<HugeObject> wp = p;
p.reset();  // make_shared: 对象析构但内存未释放
            // new:         对象析构且内存释放
```

---

### Q4: 如何避免循环引用？

```cpp
// 规则：明确所有权关系
// 1. 父子关系：父→子用 shared_ptr，子→父用 weak_ptr
// 2. 观察者模式：Subject 用 weak_ptr 持有 Observer
// 3. 缓存：Cache 用 weak_ptr，允许对象在无人使用时被回收
// 4. 回调：回调对象用 weak_ptr 捕获目标，避免延长生命周期

// 检测工具：
// - Valgrind (Linux)
// - AddressSanitizer (LeakSanitizer)
// - Visual Studio Memory Profiler (Windows)
```

---

### Q5: shared_ptr 的实现原理？

```cpp
template<typename T>
class shared_ptr {
private:
    T* ptr_;                    // 指向对象
    ControlBlock* control_;     // 指向控制块
    
public:
    shared_ptr(T* p) : ptr_(p) {
        control_ = new ControlBlock();
        control_->ref_count = 1;
    }
    
    // 拷贝构造：增加引用计数
    shared_ptr(const shared_ptr& other) 
        : ptr_(other.ptr_), control_(other.control_) {
        if (control_) {
            control_->add_ref();  // 原子操作
        }
    }
    
    // 析构：减少引用计数
    ~shared_ptr() {
        if (control_) {
            control_->release();  // 原子递减，归零则删除
        }
    }
    
    T* get() const { return ptr_; }
    T& operator*() const { return *ptr_; }
    T* operator->() const { return ptr_; }
    long use_count() const { return control_->ref_count; }
};

struct ControlBlock {
    std::atomic<long> ref_count;    // shared_ptr 计数
    std::atomic<long> weak_count;   // weak_ptr 计数
    void (*deleter)(void*);         // 删除器
    void (*deallocator)(void*);     // 内存释放器
};
```

---

## 📚 总结

### 🎯 核心要点
1. **循环引用** - 用 `weak_ptr` 打破循环
2. **双重释放** - 不要用同一个裸指针初始化多个 `shared_ptr`
3. **this 指针** - 继承 `enable_shared_from_this`
4. **线程安全** - 引用计数安全，对象本身不安全
5. **性能优化** - 优先 `make_shared`，参数传递用引用

### ⚠️ 常见陷阱
- 忘记检查 `weak_ptr.lock()` 结果
- 频繁拷贝 `shared_ptr` 导致性能问题
- `make_shared` 延迟释放大对象内存
- 在构造函数中调用 `shared_from_this()`
- 数组的特殊处理（C++17 前需自定义删除器）

### 🚀 最佳实践
```cpp
// 1. 默认使用 unique_ptr，需要共享才用 shared_ptr
// 2. 优先 make_shared（性能、异常安全）
// 3. 参数传递：不涉及所有权用引用
// 4. 循环引用：明确所有权，弱引用用 weak_ptr
// 5. 线程共享：保护共享对象，而非 shared_ptr 本身
```

---

**记住这句话**：`shared_ptr` 管理的是**所有权**，而不仅仅是指针！

