/*
 * VkLayer_vg_x11_shm — Pure userspace Vulkan X11 WSI Layer for Modal / gVisor GPUs.
 *
 * Modal's gVisor nvproxy exposes full NVIDIA Vulkan 1.4 rendering (/dev/nvidia0,
 * /dev/nvidiactl, /dev/nvidia-uvm) but omits /dev/nvidia-modeset and /dev/dri,
 * causing NVIDIA's proprietary X11 WSI to fail swapchain creation.
 *
 * This implicit Vulkan layer implements VK_KHR_surface, VK_KHR_xcb_surface,
 * VK_KHR_xlib_surface, and VK_KHR_swapchain completely in userspace:
 *   - Strips WSI extensions before forwarding vkCreateDevice to the ICD
 *   - Rewrites VK_IMAGE_LAYOUT_PRESENT_SRC_KHR -> VK_IMAGE_LAYOUT_GENERAL
 *   - Allocates real DEVICE_LOCAL GPU VkImages for the swapchain
 *   - On vkQueuePresentKHR, copies the rendered VkImage into a host-visible
 *     staging buffer on the GPU and blits pixels into the X11 window (Xvfb)
 *     via MIT-SHM (xcb_shm_put_image) with automatic xcb_put_image fallback.
 *
 * Build (Ubuntu 24.04):
 *   gcc -O2 -shared -fPIC -Wall -Wextra vg_wsi_x11.c \
 *       -o libVkLayer_vg_x11_shm.so \
 *       -lxcb -lxcb-shm -lX11 -lX11-xcb -lpthread -ldl
 */

#define _GNU_SOURCE
#define VK_USE_PLATFORM_XCB_KHR
#define VK_USE_PLATFORM_XLIB_KHR

#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>

#include <X11/Xlib.h>
#include <X11/Xlib-xcb.h>
#include <xcb/xcb.h>
#include <xcb/shm.h>

#include <sys/ipc.h>
#include <sys/mman.h>
#include <sys/shm.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <stdatomic.h>

#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define VG_LAYER_NAME "VK_LAYER_VIDYAGYM_x11_shm"
#define VG_MAX_SWAPCHAIN_IMAGES 8
#define VG_MAX_ENTRIES 128

#ifndef VK_LAYER_EXPORT
#define VK_LAYER_EXPORT __attribute__((visibility("default")))
#endif

static bool g_debug = false;

static void vg_init_debug(void) {
    static bool initialized = false;
    if (!initialized) {
        const char *env = getenv("VG_WSI_DEBUG");
        g_debug = (env && env[0] == '1');
        initialized = true;
    }
}

#define VG_LOG(...) do { if (g_debug) { fprintf(stderr, "[vg_wsi_x11] " __VA_ARGS__); fprintf(stderr, "\n"); fflush(stderr); } } while (0)

static inline void *dispatch_key(const void *obj) {
    return *(void **)obj;
}

/* -------------------------------------------------------------------------- */
/* Instance & Device Dispatch Tables                                          */
/* -------------------------------------------------------------------------- */

typedef struct {
    void *key;
    VkInstance instance;
    PFN_vkGetInstanceProcAddr gipa;
    PFN_vkDestroyInstance DestroyInstance;
    PFN_vkEnumeratePhysicalDevices EnumeratePhysicalDevices;
    PFN_vkGetPhysicalDeviceProperties GetPhysicalDeviceProperties;
    PFN_vkGetPhysicalDeviceMemoryProperties GetPhysicalDeviceMemoryProperties;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties GetPhysicalDeviceQueueFamilyProperties;
    PFN_vkEnumerateDeviceExtensionProperties EnumerateDeviceExtensionProperties;
    PFN_vkCreateDevice CreateDevice;
} InstanceData;

typedef struct {
    VkQueue queue;
    uint32_t family_index;
} QueueRecord;

typedef struct {
    void *key;
    VkDevice device;
    VkPhysicalDevice phys_dev;
    InstanceData *inst;
    PFN_vkGetDeviceProcAddr gdpa;
    PFN_vkDestroyDevice DestroyDevice;
    PFN_vkGetDeviceQueue GetDeviceQueue;
    PFN_vkGetDeviceQueue2 GetDeviceQueue2;
    PFN_vkCreateImage CreateImage;
    PFN_vkDestroyImage DestroyImage;
    PFN_vkGetImageMemoryRequirements GetImageMemoryRequirements;
    PFN_vkAllocateMemory AllocateMemory;
    PFN_vkFreeMemory FreeMemory;
    PFN_vkBindImageMemory BindImageMemory;
    PFN_vkCreateBuffer CreateBuffer;
    PFN_vkDestroyBuffer DestroyBuffer;
    PFN_vkGetBufferMemoryRequirements GetBufferMemoryRequirements;
    PFN_vkBindBufferMemory BindBufferMemory;
    PFN_vkMapMemory MapMemory;
    PFN_vkUnmapMemory UnmapMemory;
    PFN_vkCreateCommandPool CreateCommandPool;
    PFN_vkDestroyCommandPool DestroyCommandPool;
    PFN_vkAllocateCommandBuffers AllocateCommandBuffers;
    PFN_vkFreeCommandBuffers FreeCommandBuffers;
    PFN_vkBeginCommandBuffer BeginCommandBuffer;
    PFN_vkEndCommandBuffer EndCommandBuffer;
    PFN_vkResetCommandBuffer ResetCommandBuffer;
    PFN_vkCmdPipelineBarrier CmdPipelineBarrier;
    PFN_vkCmdPipelineBarrier2 CmdPipelineBarrier2;
    PFN_vkCmdPipelineBarrier2KHR CmdPipelineBarrier2KHR;
    PFN_vkCmdCopyImageToBuffer CmdCopyImageToBuffer;
    PFN_vkCreateRenderPass CreateRenderPass;
    PFN_vkCreateRenderPass2 CreateRenderPass2;
    PFN_vkCreateRenderPass2KHR CreateRenderPass2KHR;
    PFN_vkCreateFence CreateFence;
    PFN_vkDestroyFence DestroyFence;
    PFN_vkResetFences ResetFences;
    PFN_vkWaitForFences WaitForFences;
    PFN_vkQueueSubmit QueueSubmit;
    PFN_vkQueueWaitIdle QueueWaitIdle;
    PFN_vkDeviceWaitIdle DeviceWaitIdle;

    QueueRecord queues[32];
    uint32_t queue_count;
    VkQueue default_queue;
    uint32_t default_queue_family;
} DeviceData;

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static InstanceData *g_instances[VG_MAX_ENTRIES];
static DeviceData *g_devices[VG_MAX_ENTRIES];

static InstanceData *find_instance(const void *obj) {
    void *k = dispatch_key(obj);
    pthread_mutex_lock(&g_lock);
    for (int i = 0; i < VG_MAX_ENTRIES; i++) {
        if (g_instances[i] && g_instances[i]->key == k) {
            InstanceData *res = g_instances[i];
            pthread_mutex_unlock(&g_lock);
            return res;
        }
    }
    pthread_mutex_unlock(&g_lock);
    return NULL;
}

static void register_instance(InstanceData *d) {
    pthread_mutex_lock(&g_lock);
    for (int i = 0; i < VG_MAX_ENTRIES; i++) {
        if (!g_instances[i]) {
            g_instances[i] = d;
            break;
        }
    }
    pthread_mutex_unlock(&g_lock);
}

static void unregister_instance(void *k) {
    pthread_mutex_lock(&g_lock);
    for (int i = 0; i < VG_MAX_ENTRIES; i++) {
        if (g_instances[i] && g_instances[i]->key == k) {
            free(g_instances[i]);
            g_instances[i] = NULL;
            break;
        }
    }
    pthread_mutex_unlock(&g_lock);
}

static DeviceData *find_device(const void *obj) {
    void *k = dispatch_key(obj);
    pthread_mutex_lock(&g_lock);
    for (int i = 0; i < VG_MAX_ENTRIES; i++) {
        if (g_devices[i] && g_devices[i]->key == k) {
            DeviceData *res = g_devices[i];
            pthread_mutex_unlock(&g_lock);
            return res;
        }
    }
    pthread_mutex_unlock(&g_lock);
    return NULL;
}

static void register_device(DeviceData *d) {
    pthread_mutex_lock(&g_lock);
    for (int i = 0; i < VG_MAX_ENTRIES; i++) {
        if (!g_devices[i]) {
            g_devices[i] = d;
            break;
        }
    }
    pthread_mutex_unlock(&g_lock);
}

static void unregister_device(void *k) {
    pthread_mutex_lock(&g_lock);
    for (int i = 0; i < VG_MAX_ENTRIES; i++) {
        if (g_devices[i] && g_devices[i]->key == k) {
            free(g_devices[i]);
            g_devices[i] = NULL;
            break;
        }
    }
    pthread_mutex_unlock(&g_lock);
}

static uint32_t find_queue_family(DeviceData *dev, VkQueue queue) {
    pthread_mutex_lock(&g_lock);
    for (uint32_t i = 0; i < dev->queue_count; i++) {
        if (dev->queues[i].queue == queue) {
            uint32_t fam = dev->queues[i].family_index;
            pthread_mutex_unlock(&g_lock);
            return fam;
        }
    }
    uint32_t fam = dev->default_queue_family;
    pthread_mutex_unlock(&g_lock);
    return fam;
}

static void record_queue(DeviceData *dev, VkQueue queue, uint32_t family) {
    pthread_mutex_lock(&g_lock);
    if (!dev->default_queue) {
        dev->default_queue = queue;
        dev->default_queue_family = family;
    }
    for (uint32_t i = 0; i < dev->queue_count; i++) {
        if (dev->queues[i].queue == queue) {
            dev->queues[i].family_index = family;
            pthread_mutex_unlock(&g_lock);
            return;
        }
    }
    if (dev->queue_count < 32) {
        dev->queues[dev->queue_count].queue = queue;
        dev->queues[dev->queue_count].family_index = family;
        dev->queue_count++;
    }
    pthread_mutex_unlock(&g_lock);
}

/* -------------------------------------------------------------------------- */
/* Surface & Swapchain Structures                                             */
/* -------------------------------------------------------------------------- */

typedef struct {
    uint32_t magic;
    xcb_connection_t *conn;
    xcb_window_t window;
    xcb_gcontext_t gc;
    uint32_t width;
    uint32_t height;
    uint8_t depth;
    bool has_shm;
} VgSurface;

#define VG_SURFACE_MAGIC 0x56475346u /* 'VGSF' */

typedef struct {
    uint32_t magic;
    DeviceData *dev;
    VgSurface *surf;
    uint32_t width;
    uint32_t height;
    VkFormat format;
    bool swap_rb;
    uint32_t image_count;
    VkImage images[VG_MAX_SWAPCHAIN_IMAGES];
    VkDeviceMemory memories[VG_MAX_SWAPCHAIN_IMAGES];
    uint32_t next_image;

    VkBuffer staging_buf;
    VkDeviceMemory staging_mem;
    uint8_t *staging_ptr;
    size_t staging_size;

    /* Present transfer resources (created lazily on the presenting queue family) */
    bool transfer_ready;
    uint32_t transfer_family;
    VkCommandPool cmd_pool;
    VkCommandBuffer cmd_buf;
    VkFence copy_fence;

    /* Optional MIT-SHM segment for fast Xvfb blitting */
    bool shm_ready;
    int shm_id;
    uint8_t *shm_addr;
    xcb_shm_seg_t shm_seg;
    uint8_t *fallback_buf;

    /* Zero-X11 double-buffered /dev/shm RGB24 frame ring for WindowCapture (~0.1-0.3 ms) */
    int frame_shm_fd;
    uint8_t *frame_shm_map;
    size_t frame_shm_size;
    char frame_shm_path[96];
} VgSwapchain;

#define VG_SWAPCHAIN_MAGIC 0x56475343u /* 'VGSC' */
#define VG_FRAME_SHM_MAGIC 0x56474652u /* 'VGFR' */
#define VG_FRAME_SHM_VERSION 1u
#define VG_FRAME_SHM_HEADER_BYTES 64u

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t width;
    uint32_t height;
    uint32_t stride;
    uint32_t slot_bytes;
    _Atomic uint64_t seq;
    uint64_t t_ns;
    uint32_t pid;
    uint32_t reserved[5];
} VgFrameShmHeader;

static void surface_refresh_geometry(VgSurface *s) {
    if (!s || !s->conn || !s->window) return;
    xcb_get_geometry_cookie_t cookie = xcb_get_geometry(s->conn, s->window);
    xcb_get_geometry_reply_t *reply = xcb_get_geometry_reply(s->conn, cookie, NULL);
    if (reply) {
        if (reply->width > 0) s->width = reply->width;
        if (reply->height > 0) s->height = reply->height;
        if (reply->depth > 0) s->depth = reply->depth;
        free(reply);
    }
    if (s->width == 0) s->width = 640;
    if (s->height == 0) s->height = 480;
    if (s->depth == 0) s->depth = 24;
}

static bool probe_xcb_shm(xcb_connection_t *conn) {
    const xcb_query_extension_reply_t *ext = xcb_get_extension_data(conn, &xcb_shm_id);
    if (!ext || !ext->present) return false;
    xcb_shm_query_version_cookie_t c = xcb_shm_query_version(conn);
    xcb_shm_query_version_reply_t *r = xcb_shm_query_version_reply(conn, c, NULL);
    if (!r) return false;
    free(r);
    return true;
}

static uint32_t find_memory_type(
    const VkPhysicalDeviceMemoryProperties *props,
    uint32_t type_bits,
    VkMemoryPropertyFlags required
) {
    for (uint32_t i = 0; i < props->memoryTypeCount; i++) {
        if ((type_bits & (1u << i)) &&
            (props->memoryTypes[i].propertyFlags & required) == required) {
            return i;
        }
    }
    return UINT32_MAX;
}

static inline VkImageLayout rewrite_layout(VkImageLayout layout) {
    if (layout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR ||
        layout == VK_IMAGE_LAYOUT_SHARED_PRESENT_KHR) {
        return VK_IMAGE_LAYOUT_GENERAL;
    }
    return layout;
}

/* -------------------------------------------------------------------------- */
/* Extension Filtering Helpers                                                */
/* -------------------------------------------------------------------------- */

static bool is_wsi_instance_ext(const char *name) {
    return strcmp(name, VK_KHR_SURFACE_EXTENSION_NAME) == 0 ||
           strcmp(name, VK_KHR_XCB_SURFACE_EXTENSION_NAME) == 0 ||
           strcmp(name, VK_KHR_XLIB_SURFACE_EXTENSION_NAME) == 0 ||
           strcmp(name, VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME) == 0 ||
           strcmp(name, VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME) == 0 ||
           strcmp(name, "VK_EXT_surface_maintenance1") == 0;
}

static bool is_wsi_device_ext(const char *name) {
    return strcmp(name, VK_KHR_SWAPCHAIN_EXTENSION_NAME) == 0 ||
           strcmp(name, "VK_KHR_swapchain_mutable_format") == 0 ||
           strcmp(name, "VK_EXT_swapchain_maintenance1") == 0 ||
           strcmp(name, "VK_KHR_present_id") == 0 ||
           strcmp(name, "VK_KHR_present_wait") == 0 ||
           strcmp(name, "VK_EXT_hdr_metadata") == 0 ||
           strcmp(name, "VK_NV_low_latency2") == 0 ||
           strcmp(name, "VK_EXT_full_screen_exclusive") == 0;
}

static bool is_hidden_icd_device_ext(const char *name) {
    /* Hide ICD extensions that depend on the ICD's own swapchain handle. */
    return strcmp(name, "VK_EXT_swapchain_maintenance1") == 0 ||
           strcmp(name, "VK_KHR_present_id") == 0 ||
           strcmp(name, "VK_KHR_present_wait") == 0 ||
           strcmp(name, "VK_EXT_hdr_metadata") == 0 ||
           strcmp(name, "VK_NV_low_latency2") == 0 ||
           strcmp(name, "VK_EXT_full_screen_exclusive") == 0;
}

/* -------------------------------------------------------------------------- */
/* Instance Functions                                                         */
/* -------------------------------------------------------------------------- */

static VKAPI_ATTR VkResult VKAPI_CALL vg_EnumerateInstanceExtensionProperties(
    const char *pLayerName,
    uint32_t *pPropertyCount,
    VkExtensionProperties *pProperties
) {
    static const VkExtensionProperties exts[] = {
        { VK_KHR_SURFACE_EXTENSION_NAME, 25 },
        { VK_KHR_XCB_SURFACE_EXTENSION_NAME, 6 },
        { VK_KHR_XLIB_SURFACE_EXTENSION_NAME, 6 },
        { VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME, 1 },
        { VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME, 5 },
    };
    const uint32_t count = (uint32_t)(sizeof(exts) / sizeof(exts[0]));
    if (pLayerName && strcmp(pLayerName, VG_LAYER_NAME) == 0) {
        if (!pProperties) {
            *pPropertyCount = count;
            return VK_SUCCESS;
        }
        uint32_t n = *pPropertyCount < count ? *pPropertyCount : count;
        memcpy(pProperties, exts, n * sizeof(VkExtensionProperties));
        *pPropertyCount = n;
        return n < count ? VK_INCOMPLETE : VK_SUCCESS;
    }
    return VK_ERROR_LAYER_NOT_PRESENT;
}

static VKAPI_ATTR VkResult VKAPI_CALL vg_EnumerateDeviceExtensionProperties(
    VkPhysicalDevice physicalDevice,
    const char *pLayerName,
    uint32_t *pPropertyCount,
    VkExtensionProperties *pProperties
) {
    static const VkExtensionProperties dev_exts[] = {
        { VK_KHR_SWAPCHAIN_EXTENSION_NAME, 70 },
        { "VK_KHR_swapchain_mutable_format", 1 },
    };
    const uint32_t our_count = (uint32_t)(sizeof(dev_exts) / sizeof(dev_exts[0]));

    if (pLayerName && strcmp(pLayerName, VG_LAYER_NAME) == 0) {
        if (!pProperties) {
            *pPropertyCount = our_count;
            return VK_SUCCESS;
        }
        uint32_t n = *pPropertyCount < our_count ? *pPropertyCount : our_count;
        memcpy(pProperties, dev_exts, n * sizeof(VkExtensionProperties));
        *pPropertyCount = n;
        return n < our_count ? VK_INCOMPLETE : VK_SUCCESS;
    }

    InstanceData *inst = find_instance(physicalDevice);
    if (!inst || !inst->EnumerateDeviceExtensionProperties) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    /* Query downstream ICD extensions and append our WSI device extensions if missing. */
    uint32_t down_count = 0;
    VkResult r = inst->EnumerateDeviceExtensionProperties(physicalDevice, pLayerName, &down_count, NULL);
    if (r != VK_SUCCESS) return r;

    VkExtensionProperties *merged = calloc(down_count + our_count, sizeof(VkExtensionProperties));
    if (!merged) return VK_ERROR_OUT_OF_HOST_MEMORY;

    if (down_count > 0) {
        r = inst->EnumerateDeviceExtensionProperties(physicalDevice, pLayerName, &down_count, merged);
        if (r != VK_SUCCESS && r != VK_INCOMPLETE) {
            free(merged);
            return r;
        }
    }

    uint32_t total = 0;
    for (uint32_t j = 0; j < down_count; j++) {
        if (!is_hidden_icd_device_ext(merged[j].extensionName)) {
            if (total != j) merged[total] = merged[j];
            total++;
        }
    }
    for (uint32_t i = 0; i < our_count; i++) {
        bool exists = false;
        for (uint32_t j = 0; j < total; j++) {
            if (strcmp(merged[j].extensionName, dev_exts[i].extensionName) == 0) {
                exists = true;
                break;
            }
        }
        if (!exists) {
            merged[total++] = dev_exts[i];
        }
    }

    if (!pProperties) {
        *pPropertyCount = total;
        free(merged);
        return VK_SUCCESS;
    }

    uint32_t to_copy = *pPropertyCount < total ? *pPropertyCount : total;
    memcpy(pProperties, merged, to_copy * sizeof(VkExtensionProperties));
    *pPropertyCount = to_copy;
    free(merged);
    return to_copy < total ? VK_INCOMPLETE : VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL vg_CreateInstance(
    const VkInstanceCreateInfo *pCreateInfo,
    const VkAllocationCallbacks *pAllocator,
    VkInstance *pInstance
) {
    vg_init_debug();
    VkLayerInstanceCreateInfo *chain = (VkLayerInstanceCreateInfo *)pCreateInfo->pNext;
    while (chain && !(chain->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO &&
                      chain->function == VK_LAYER_LINK_INFO)) {
        chain = (VkLayerInstanceCreateInfo *)chain->pNext;
    }
    if (!chain || !chain->u.pLayerInfo) return VK_ERROR_INITIALIZATION_FAILED;

    PFN_vkGetInstanceProcAddr next_gipa = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;

    PFN_vkCreateInstance next_create = (PFN_vkCreateInstance)next_gipa(NULL, "vkCreateInstance");
    if (!next_create) return VK_ERROR_INITIALIZATION_FAILED;

    /* Strip WSI extensions so the downstream ICD never attempts /dev/nvidia-modeset init. */
    VkInstanceCreateInfo ci = *pCreateInfo;
    const char **filtered = NULL;
    if (ci.enabledExtensionCount > 0) {
        filtered = calloc(ci.enabledExtensionCount, sizeof(char *));
        if (!filtered) return VK_ERROR_OUT_OF_HOST_MEMORY;
        uint32_t n = 0;
        for (uint32_t i = 0; i < ci.enabledExtensionCount; i++) {
            if (!is_wsi_instance_ext(ci.ppEnabledExtensionNames[i])) {
                filtered[n++] = ci.ppEnabledExtensionNames[i];
            } else {
                VG_LOG("Stripping instance WSI ext: %s", ci.ppEnabledExtensionNames[i]);
            }
        }
        ci.enabledExtensionCount = n;
        ci.ppEnabledExtensionNames = filtered;
    }

    VkResult res = next_create(&ci, pAllocator, pInstance);
    free(filtered);
    if (res != VK_SUCCESS) return res;

    InstanceData *d = calloc(1, sizeof(InstanceData));
    if (!d) return VK_ERROR_OUT_OF_HOST_MEMORY;
    d->key = dispatch_key(*pInstance);
    d->instance = *pInstance;
    d->gipa = next_gipa;
    d->DestroyInstance = (PFN_vkDestroyInstance)next_gipa(*pInstance, "vkDestroyInstance");
    d->EnumeratePhysicalDevices = (PFN_vkEnumeratePhysicalDevices)next_gipa(*pInstance, "vkEnumeratePhysicalDevices");
    d->GetPhysicalDeviceProperties = (PFN_vkGetPhysicalDeviceProperties)next_gipa(*pInstance, "vkGetPhysicalDeviceProperties");
    d->GetPhysicalDeviceMemoryProperties = (PFN_vkGetPhysicalDeviceMemoryProperties)next_gipa(*pInstance, "vkGetPhysicalDeviceMemoryProperties");
    d->GetPhysicalDeviceQueueFamilyProperties = (PFN_vkGetPhysicalDeviceQueueFamilyProperties)next_gipa(*pInstance, "vkGetPhysicalDeviceQueueFamilyProperties");
    d->EnumerateDeviceExtensionProperties = (PFN_vkEnumerateDeviceExtensionProperties)next_gipa(*pInstance, "vkEnumerateDeviceExtensionProperties");
    d->CreateDevice = (PFN_vkCreateDevice)next_gipa(*pInstance, "vkCreateDevice");
    register_instance(d);
    VG_LOG("vkCreateInstance OK (instance=%p)", (void *)*pInstance);
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL vg_DestroyInstance(
    VkInstance instance,
    const VkAllocationCallbacks *pAllocator
) {
    if (!instance) return;
    InstanceData *d = find_instance(instance);
    if (d && d->DestroyInstance) {
        d->DestroyInstance(instance, pAllocator);
    }
    unregister_instance(dispatch_key(instance));
}

/* -------------------------------------------------------------------------- */
/* X11 Surface Implementation (XCB + Xlib)                                    */
/* -------------------------------------------------------------------------- */

static VkResult create_surface_common(
    xcb_connection_t *conn,
    xcb_window_t window,
    VkSurfaceKHR *pSurface
) {
    if (!conn || !window) return VK_ERROR_INITIALIZATION_FAILED;
    VgSurface *s = calloc(1, sizeof(VgSurface));
    if (!s) return VK_ERROR_OUT_OF_HOST_MEMORY;
    s->magic = VG_SURFACE_MAGIC;
    s->conn = conn;
    s->window = window;
    s->gc = xcb_generate_id(conn);
    uint32_t vals[1] = {0};
    xcb_create_gc(conn, s->gc, window, XCB_GC_GRAPHICS_EXPOSURES, vals);
    xcb_flush(conn);
    s->has_shm = probe_xcb_shm(conn);
    surface_refresh_geometry(s);
    *pSurface = (VkSurfaceKHR)(uintptr_t)s;
    VG_LOG("Created X11 surface=%p win=0x%x %ux%u depth=%u shm=%d",
           (void *)s, (unsigned)window, s->width, s->height, s->depth, s->has_shm);
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL vg_CreateXcbSurfaceKHR(
    VkInstance instance,
    const VkXcbSurfaceCreateInfoKHR *pCreateInfo,
    const VkAllocationCallbacks *pAllocator,
    VkSurfaceKHR *pSurface
) {
    (void)instance;
    (void)pAllocator;
    return create_surface_common(pCreateInfo->connection, pCreateInfo->window, pSurface);
}

static VKAPI_ATTR VkResult VKAPI_CALL vg_CreateXlibSurfaceKHR(
    VkInstance instance,
    const VkXlibSurfaceCreateInfoKHR *pCreateInfo,
    const VkAllocationCallbacks *pAllocator,
    VkSurfaceKHR *pSurface
) {
    (void)instance;
    (void)pAllocator;
    xcb_connection_t *conn = XGetXCBConnection(pCreateInfo->dpy);
    return create_surface_common(conn, (xcb_window_t)pCreateInfo->window, pSurface);
}

static VKAPI_ATTR void VKAPI_CALL vg_DestroySurfaceKHR(
    VkInstance instance,
    VkSurfaceKHR surface,
    const VkAllocationCallbacks *pAllocator
) {
    (void)instance;
    (void)pAllocator;
    if (!surface) return;
    VgSurface *s = (VgSurface *)(uintptr_t)surface;
    if (s->magic != VG_SURFACE_MAGIC) return;
    if (s->conn && s->gc) {
        xcb_free_gc(s->conn, s->gc);
        xcb_flush(s->conn);
    }
    s->magic = 0;
    free(s);
}

static VKAPI_ATTR VkBool32 VKAPI_CALL vg_GetPhysicalDeviceXcbPresentationSupportKHR(
    VkPhysicalDevice physicalDevice,
    uint32_t queueFamilyIndex,
    xcb_connection_t *connection,
    xcb_visualid_t visual_id
) {
    (void)physicalDevice;
    (void)queueFamilyIndex;
    (void)connection;
    (void)visual_id;
    return VK_TRUE;
}

static VKAPI_ATTR VkBool32 VKAPI_CALL vg_GetPhysicalDeviceXlibPresentationSupportKHR(
    VkPhysicalDevice physicalDevice,
    uint32_t queueFamilyIndex,
    Display *dpy,
    VisualID visualID
) {
    (void)physicalDevice;
    (void)queueFamilyIndex;
    (void)dpy;
    (void)visualID;
    return VK_TRUE;
}

static VKAPI_ATTR VkResult VKAPI_CALL vg_GetPhysicalDeviceSurfaceSupportKHR(
    VkPhysicalDevice physicalDevice,
    uint32_t queueFamilyIndex,
    VkSurfaceKHR surface,
    VkBool32 *pSupported
) {
    (void)surface;
    InstanceData *inst = find_instance(physicalDevice);
    if (inst && inst->GetPhysicalDeviceQueueFamilyProperties) {
        uint32_t qcount = 0;
        inst->GetPhysicalDeviceQueueFamilyProperties(physicalDevice, &qcount, NULL);
        if (queueFamilyIndex < qcount) {
            VkQueueFamilyProperties *qprops = calloc(qcount, sizeof(VkQueueFamilyProperties));
            if (qprops) {
                inst->GetPhysicalDeviceQueueFamilyProperties(physicalDevice, &qcount, qprops);
                *pSupported = (qprops[queueFamilyIndex].queueFlags & VK_QUEUE_GRAPHICS_BIT) ? VK_TRUE : VK_FALSE;
                free(qprops);
                return VK_SUCCESS;
            }
        }
    }
    *pSupported = VK_TRUE;
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL vg_GetPhysicalDeviceSurfaceCapabilitiesKHR(
    VkPhysicalDevice physicalDevice,
    VkSurfaceKHR surface,
    VkSurfaceCapabilitiesKHR *pCaps
) {
    (void)physicalDevice;
    VgSurface *s = (VgSurface *)(uintptr_t)surface;
    surface_refresh_geometry(s);
    memset(pCaps, 0, sizeof(*pCaps));
    pCaps->minImageCount = 2;
    pCaps->maxImageCount = VG_MAX_SWAPCHAIN_IMAGES;
    pCaps->currentExtent.width = s ? s->width : 640;
    pCaps->currentExtent.height = s ? s->height : 480;
    pCaps->minImageExtent.width = 1;
    pCaps->minImageExtent.height = 1;
    pCaps->maxImageExtent.width = 16384;
    pCaps->maxImageExtent.height = 16384;
    pCaps->maxImageArrayLayers = 1;
    pCaps->supportedTransforms = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    pCaps->currentTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    pCaps->supportedCompositeAlpha =
        VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR | VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
    pCaps->supportedUsageFlags =
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT |
        VK_IMAGE_USAGE_SAMPLED_BIT |
        VK_IMAGE_USAGE_STORAGE_BIT;
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL vg_GetPhysicalDeviceSurfaceCapabilities2KHR(
    VkPhysicalDevice physicalDevice,
    const VkPhysicalDeviceSurfaceInfo2KHR *pSurfaceInfo,
    VkSurfaceCapabilities2KHR *pSurfaceCapabilities
) {
    return vg_GetPhysicalDeviceSurfaceCapabilitiesKHR(
        physicalDevice, pSurfaceInfo->surface, &pSurfaceCapabilities->surfaceCapabilities
    );
}

static const VkSurfaceFormatKHR g_surface_formats[] = {
    { VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR },
    { VK_FORMAT_B8G8R8A8_SRGB,  VK_COLOR_SPACE_SRGB_NONLINEAR_KHR },
    { VK_FORMAT_R8G8B8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR },
    { VK_FORMAT_R8G8B8A8_SRGB,  VK_COLOR_SPACE_SRGB_NONLINEAR_KHR },
};

static VKAPI_ATTR VkResult VKAPI_CALL vg_GetPhysicalDeviceSurfaceFormatsKHR(
    VkPhysicalDevice physicalDevice,
    VkSurfaceKHR surface,
    uint32_t *pSurfaceFormatCount,
    VkSurfaceFormatKHR *pSurfaceFormats
) {
    (void)physicalDevice;
    (void)surface;
    const uint32_t count = (uint32_t)(sizeof(g_surface_formats) / sizeof(g_surface_formats[0]));
    if (!pSurfaceFormats) {
        *pSurfaceFormatCount = count;
        return VK_SUCCESS;
    }
    uint32_t n = *pSurfaceFormatCount < count ? *pSurfaceFormatCount : count;
    memcpy(pSurfaceFormats, g_surface_formats, n * sizeof(VkSurfaceFormatKHR));
    *pSurfaceFormatCount = n;
    return n < count ? VK_INCOMPLETE : VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL vg_GetPhysicalDeviceSurfaceFormats2KHR(
    VkPhysicalDevice physicalDevice,
    const VkPhysicalDeviceSurfaceInfo2KHR *pSurfaceInfo,
    uint32_t *pSurfaceFormatCount,
    VkSurfaceFormat2KHR *pSurfaceFormats
) {
    (void)physicalDevice;
    (void)pSurfaceInfo;
    const uint32_t count = (uint32_t)(sizeof(g_surface_formats) / sizeof(g_surface_formats[0]));
    if (!pSurfaceFormats) {
        *pSurfaceFormatCount = count;
        return VK_SUCCESS;
    }
    uint32_t n = *pSurfaceFormatCount < count ? *pSurfaceFormatCount : count;
    for (uint32_t i = 0; i < n; i++) {
        pSurfaceFormats[i].sType = VK_STRUCTURE_TYPE_SURFACE_FORMAT_2_KHR;
        pSurfaceFormats[i].pNext = NULL;
        pSurfaceFormats[i].surfaceFormat = g_surface_formats[i];
    }
    *pSurfaceFormatCount = n;
    return n < count ? VK_INCOMPLETE : VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL vg_GetPhysicalDeviceSurfacePresentModesKHR(
    VkPhysicalDevice physicalDevice,
    VkSurfaceKHR surface,
    uint32_t *pPresentModeCount,
    VkPresentModeKHR *pPresentModes
) {
    (void)physicalDevice;
    (void)surface;
    static const VkPresentModeKHR modes[] = {
        VK_PRESENT_MODE_FIFO_KHR,
        VK_PRESENT_MODE_IMMEDIATE_KHR,
        VK_PRESENT_MODE_MAILBOX_KHR,
    };
    const uint32_t count = (uint32_t)(sizeof(modes) / sizeof(modes[0]));
    if (!pPresentModes) {
        *pPresentModeCount = count;
        return VK_SUCCESS;
    }
    uint32_t n = *pPresentModeCount < count ? *pPresentModeCount : count;
    memcpy(pPresentModes, modes, n * sizeof(VkPresentModeKHR));
    *pPresentModeCount = n;
    return n < count ? VK_INCOMPLETE : VK_SUCCESS;
}

/* -------------------------------------------------------------------------- */
/* Device Creation & Layout Rewriting                                         */
/* -------------------------------------------------------------------------- */

static VKAPI_ATTR VkResult VKAPI_CALL vg_CreateDevice(
    VkPhysicalDevice physicalDevice,
    const VkDeviceCreateInfo *pCreateInfo,
    const VkAllocationCallbacks *pAllocator,
    VkDevice *pDevice
) {
    VkLayerDeviceCreateInfo *chain = (VkLayerDeviceCreateInfo *)pCreateInfo->pNext;
    while (chain && !(chain->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO &&
                      chain->function == VK_LAYER_LINK_INFO)) {
        chain = (VkLayerDeviceCreateInfo *)chain->pNext;
    }
    if (!chain || !chain->u.pLayerInfo) return VK_ERROR_INITIALIZATION_FAILED;

    PFN_vkGetInstanceProcAddr next_gipa = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    PFN_vkGetDeviceProcAddr next_gdpa = chain->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;

    InstanceData *inst = find_instance(physicalDevice);
    if (!inst) return VK_ERROR_INITIALIZATION_FAILED;

    PFN_vkCreateDevice next_create = (PFN_vkCreateDevice)next_gipa(inst->instance, "vkCreateDevice");
    if (!next_create) return VK_ERROR_INITIALIZATION_FAILED;

    /* Strip VK_KHR_swapchain and related WSI extensions so the ICD runs pure offscreen Vulkan. */
    VkDeviceCreateInfo ci = *pCreateInfo;
    const char **filtered = NULL;
    if (ci.enabledExtensionCount > 0) {
        filtered = calloc(ci.enabledExtensionCount, sizeof(char *));
        if (!filtered) return VK_ERROR_OUT_OF_HOST_MEMORY;
        uint32_t n = 0;
        for (uint32_t i = 0; i < ci.enabledExtensionCount; i++) {
            if (!is_wsi_device_ext(ci.ppEnabledExtensionNames[i])) {
                filtered[n++] = ci.ppEnabledExtensionNames[i];
            } else {
                VG_LOG("Stripping device WSI ext: %s", ci.ppEnabledExtensionNames[i]);
            }
        }
        ci.enabledExtensionCount = n;
        ci.ppEnabledExtensionNames = filtered;
    }

    VkResult res = next_create(physicalDevice, &ci, pAllocator, pDevice);
    free(filtered);
    if (res != VK_SUCCESS) return res;

    DeviceData *d = calloc(1, sizeof(DeviceData));
    if (!d) return VK_ERROR_OUT_OF_HOST_MEMORY;
    d->key = dispatch_key(*pDevice);
    d->device = *pDevice;
    d->phys_dev = physicalDevice;
    d->inst = inst;
    d->gdpa = next_gdpa;

#define LOAD_DEV(fn) d->fn = (PFN_vk##fn)next_gdpa(*pDevice, "vk" #fn)
    LOAD_DEV(DestroyDevice);
    LOAD_DEV(GetDeviceQueue);
    LOAD_DEV(GetDeviceQueue2);
    LOAD_DEV(CreateImage);
    LOAD_DEV(DestroyImage);
    LOAD_DEV(GetImageMemoryRequirements);
    LOAD_DEV(AllocateMemory);
    LOAD_DEV(FreeMemory);
    LOAD_DEV(BindImageMemory);
    LOAD_DEV(CreateBuffer);
    LOAD_DEV(DestroyBuffer);
    LOAD_DEV(GetBufferMemoryRequirements);
    LOAD_DEV(BindBufferMemory);
    LOAD_DEV(MapMemory);
    LOAD_DEV(UnmapMemory);
    LOAD_DEV(CreateCommandPool);
    LOAD_DEV(DestroyCommandPool);
    LOAD_DEV(AllocateCommandBuffers);
    LOAD_DEV(FreeCommandBuffers);
    LOAD_DEV(BeginCommandBuffer);
    LOAD_DEV(EndCommandBuffer);
    LOAD_DEV(ResetCommandBuffer);
    LOAD_DEV(CmdPipelineBarrier);
    LOAD_DEV(CmdPipelineBarrier2);
    LOAD_DEV(CmdPipelineBarrier2KHR);
    LOAD_DEV(CmdCopyImageToBuffer);
    LOAD_DEV(CreateRenderPass);
    LOAD_DEV(CreateRenderPass2);
    LOAD_DEV(CreateRenderPass2KHR);
    LOAD_DEV(CreateFence);
    LOAD_DEV(DestroyFence);
    LOAD_DEV(ResetFences);
    LOAD_DEV(WaitForFences);
    LOAD_DEV(QueueSubmit);
    LOAD_DEV(QueueWaitIdle);
    LOAD_DEV(DeviceWaitIdle);
#undef LOAD_DEV

    register_device(d);
    VG_LOG("vkCreateDevice OK (device=%p)", (void *)*pDevice);
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL vg_DestroyDevice(
    VkDevice device,
    const VkAllocationCallbacks *pAllocator
) {
    if (!device) return;
    DeviceData *d = find_device(device);
    if (d && d->DestroyDevice) {
        d->DestroyDevice(device, pAllocator);
    }
    unregister_device(dispatch_key(device));
}

static VKAPI_ATTR void VKAPI_CALL vg_GetDeviceQueue(
    VkDevice device,
    uint32_t queueFamilyIndex,
    uint32_t queueIndex,
    VkQueue *pQueue
) {
    DeviceData *d = find_device(device);
    d->GetDeviceQueue(device, queueFamilyIndex, queueIndex, pQueue);
    if (pQueue && *pQueue) {
        record_queue(d, *pQueue, queueFamilyIndex);
    }
}

static VKAPI_ATTR void VKAPI_CALL vg_GetDeviceQueue2(
    VkDevice device,
    const VkDeviceQueueInfo2 *pQueueInfo,
    VkQueue *pQueue
) {
    DeviceData *d = find_device(device);
    d->GetDeviceQueue2(device, pQueueInfo, pQueue);
    if (pQueue && *pQueue && pQueueInfo) {
        record_queue(d, *pQueue, pQueueInfo->queueFamilyIndex);
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL vg_CreateRenderPass(
    VkDevice device,
    const VkRenderPassCreateInfo *pCreateInfo,
    const VkAllocationCallbacks *pAllocator,
    VkRenderPass *pRenderPass
) {
    DeviceData *d = find_device(device);
    if (!pCreateInfo || pCreateInfo->attachmentCount == 0) {
        return d->CreateRenderPass(device, pCreateInfo, pAllocator, pRenderPass);
    }
    VkRenderPassCreateInfo ci = *pCreateInfo;
    VkAttachmentDescription *atts = malloc(ci.attachmentCount * sizeof(VkAttachmentDescription));
    if (!atts) return VK_ERROR_OUT_OF_HOST_MEMORY;
    memcpy(atts, ci.pAttachments, ci.attachmentCount * sizeof(VkAttachmentDescription));
    for (uint32_t i = 0; i < ci.attachmentCount; i++) {
        atts[i].initialLayout = rewrite_layout(atts[i].initialLayout);
        atts[i].finalLayout = rewrite_layout(atts[i].finalLayout);
    }
    ci.pAttachments = atts;
    VkResult r = d->CreateRenderPass(device, &ci, pAllocator, pRenderPass);
    free(atts);
    return r;
}

static VkResult create_render_pass2_impl(
    PFN_vkCreateRenderPass2 fn,
    VkDevice device,
    const VkRenderPassCreateInfo2 *pCreateInfo,
    const VkAllocationCallbacks *pAllocator,
    VkRenderPass *pRenderPass
) {
    if (!pCreateInfo || pCreateInfo->attachmentCount == 0) {
        return fn(device, pCreateInfo, pAllocator, pRenderPass);
    }
    VkRenderPassCreateInfo2 ci = *pCreateInfo;
    VkAttachmentDescription2 *atts = malloc(ci.attachmentCount * sizeof(VkAttachmentDescription2));
    if (!atts) return VK_ERROR_OUT_OF_HOST_MEMORY;
    memcpy(atts, ci.pAttachments, ci.attachmentCount * sizeof(VkAttachmentDescription2));
    for (uint32_t i = 0; i < ci.attachmentCount; i++) {
        atts[i].initialLayout = rewrite_layout(atts[i].initialLayout);
        atts[i].finalLayout = rewrite_layout(atts[i].finalLayout);
    }
    ci.pAttachments = atts;
    VkResult r = fn(device, &ci, pAllocator, pRenderPass);
    free(atts);
    return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL vg_CreateRenderPass2(
    VkDevice device,
    const VkRenderPassCreateInfo2 *pCreateInfo,
    const VkAllocationCallbacks *pAllocator,
    VkRenderPass *pRenderPass
) {
    DeviceData *d = find_device(device);
    return create_render_pass2_impl(d->CreateRenderPass2, device, pCreateInfo, pAllocator, pRenderPass);
}

static VKAPI_ATTR VkResult VKAPI_CALL vg_CreateRenderPass2KHR(
    VkDevice device,
    const VkRenderPassCreateInfo2 *pCreateInfo,
    const VkAllocationCallbacks *pAllocator,
    VkRenderPass *pRenderPass
) {
    DeviceData *d = find_device(device);
    PFN_vkCreateRenderPass2 fn = d->CreateRenderPass2KHR ? d->CreateRenderPass2KHR : d->CreateRenderPass2;
    return create_render_pass2_impl(fn, device, pCreateInfo, pAllocator, pRenderPass);
}

static VKAPI_ATTR void VKAPI_CALL vg_CmdPipelineBarrier(
    VkCommandBuffer commandBuffer,
    VkPipelineStageFlags srcStageMask,
    VkPipelineStageFlags dstStageMask,
    VkDependencyFlags dependencyFlags,
    uint32_t memoryBarrierCount,
    const VkMemoryBarrier *pMemoryBarriers,
    uint32_t bufferMemoryBarrierCount,
    const VkBufferMemoryBarrier *pBufferMemoryBarriers,
    uint32_t imageMemoryBarrierCount,
    const VkImageMemoryBarrier *pImageMemoryBarriers
) {
    DeviceData *d = find_device(commandBuffer);
    if (imageMemoryBarrierCount == 0 || !pImageMemoryBarriers) {
        d->CmdPipelineBarrier(
            commandBuffer, srcStageMask, dstStageMask, dependencyFlags,
            memoryBarrierCount, pMemoryBarriers,
            bufferMemoryBarrierCount, pBufferMemoryBarriers,
            imageMemoryBarrierCount, pImageMemoryBarriers
        );
        return;
    }
    VkImageMemoryBarrier *barriers = malloc(imageMemoryBarrierCount * sizeof(VkImageMemoryBarrier));
    if (!barriers) return;
    memcpy(barriers, pImageMemoryBarriers, imageMemoryBarrierCount * sizeof(VkImageMemoryBarrier));
    for (uint32_t i = 0; i < imageMemoryBarrierCount; i++) {
        barriers[i].oldLayout = rewrite_layout(barriers[i].oldLayout);
        barriers[i].newLayout = rewrite_layout(barriers[i].newLayout);
    }
    d->CmdPipelineBarrier(
        commandBuffer, srcStageMask, dstStageMask, dependencyFlags,
        memoryBarrierCount, pMemoryBarriers,
        bufferMemoryBarrierCount, pBufferMemoryBarriers,
        imageMemoryBarrierCount, barriers
    );
    free(barriers);
}

static void cmd_pipeline_barrier2_impl(
    PFN_vkCmdPipelineBarrier2 fn,
    VkCommandBuffer commandBuffer,
    const VkDependencyInfo *pDependencyInfo
) {
    if (!pDependencyInfo || pDependencyInfo->imageMemoryBarrierCount == 0) {
        fn(commandBuffer, pDependencyInfo);
        return;
    }
    VkDependencyInfo dep = *pDependencyInfo;
    VkImageMemoryBarrier2 *barriers = malloc(dep.imageMemoryBarrierCount * sizeof(VkImageMemoryBarrier2));
    if (!barriers) return;
    memcpy(barriers, dep.pImageMemoryBarriers, dep.imageMemoryBarrierCount * sizeof(VkImageMemoryBarrier2));
    for (uint32_t i = 0; i < dep.imageMemoryBarrierCount; i++) {
        barriers[i].oldLayout = rewrite_layout(barriers[i].oldLayout);
        barriers[i].newLayout = rewrite_layout(barriers[i].newLayout);
    }
    dep.pImageMemoryBarriers = barriers;
    fn(commandBuffer, &dep);
    free(barriers);
}

static VKAPI_ATTR void VKAPI_CALL vg_CmdPipelineBarrier2(
    VkCommandBuffer commandBuffer,
    const VkDependencyInfo *pDependencyInfo
) {
    DeviceData *d = find_device(commandBuffer);
    cmd_pipeline_barrier2_impl(d->CmdPipelineBarrier2, commandBuffer, pDependencyInfo);
}

static VKAPI_ATTR void VKAPI_CALL vg_CmdPipelineBarrier2KHR(
    VkCommandBuffer commandBuffer,
    const VkDependencyInfo *pDependencyInfo
) {
    DeviceData *d = find_device(commandBuffer);
    PFN_vkCmdPipelineBarrier2 fn = d->CmdPipelineBarrier2KHR ? d->CmdPipelineBarrier2KHR : d->CmdPipelineBarrier2;
    cmd_pipeline_barrier2_impl(fn, commandBuffer, pDependencyInfo);
}

/* -------------------------------------------------------------------------- */
/* Swapchain Implementation                                                   */
/* -------------------------------------------------------------------------- */

static void swapchain_destroy_frame_shm(VgSwapchain *sc) {
    if (sc->frame_shm_map && sc->frame_shm_map != MAP_FAILED) {
        munmap(sc->frame_shm_map, sc->frame_shm_size);
        sc->frame_shm_map = NULL;
    }
    if (sc->frame_shm_fd >= 0) {
        close(sc->frame_shm_fd);
        sc->frame_shm_fd = -1;
    }
    if (sc->frame_shm_path[0] != '\0') {
        unlink(sc->frame_shm_path);
        sc->frame_shm_path[0] = '\0';
    }
    sc->frame_shm_size = 0;
}

static void swapchain_init_frame_shm(VgSwapchain *sc) {
    sc->frame_shm_fd = -1;
    sc->frame_shm_map = NULL;
    sc->frame_shm_size = 0;
    sc->frame_shm_path[0] = '\0';

    if (!sc->surf || !sc->surf->window || getenv("VG_WSI_NO_FRAME_SHM")) return;
    uint32_t stride = sc->width * 3u;
    size_t slot_bytes = (size_t)stride * (size_t)sc->height;
    size_t total = (size_t)VG_FRAME_SHM_HEADER_BYTES + slot_bytes * 2u;
    if (slot_bytes == 0 || total > (128u * 1024u * 1024u)) return;

    snprintf(sc->frame_shm_path, sizeof(sc->frame_shm_path),
             "/dev/shm/vidyagym-wsi-%u.shm", (unsigned)sc->surf->window);
    int fd = open(sc->frame_shm_path, O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) {
        sc->frame_shm_path[0] = '\0';
        return;
    }
    if (ftruncate(fd, (off_t)total) != 0) {
        close(fd);
        unlink(sc->frame_shm_path);
        sc->frame_shm_path[0] = '\0';
        return;
    }
    void *map = mmap(NULL, total, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) {
        close(fd);
        unlink(sc->frame_shm_path);
        sc->frame_shm_path[0] = '\0';
        return;
    }
    VgFrameShmHeader *hdr = (VgFrameShmHeader *)map;
    memset(hdr, 0, VG_FRAME_SHM_HEADER_BYTES);
    hdr->magic = VG_FRAME_SHM_MAGIC;
    hdr->version = VG_FRAME_SHM_VERSION;
    hdr->width = sc->width;
    hdr->height = sc->height;
    hdr->stride = stride;
    hdr->slot_bytes = (uint32_t)slot_bytes;
    hdr->pid = (uint32_t)getpid();
    atomic_store_explicit(&hdr->seq, 0, memory_order_release);

    sc->frame_shm_fd = fd;
    sc->frame_shm_map = (uint8_t *)map;
    sc->frame_shm_size = total;
    VG_LOG("Swapchain direct frame SHM ready: %s (%ux%u, %zu bytes)",
           sc->frame_shm_path, sc->width, sc->height, total);
}

static void publish_swapchain_frame_shm(VgSwapchain *sc) {
    if (!sc->frame_shm_map || !sc->staging_ptr) return;
    VgFrameShmHeader *hdr = (VgFrameShmHeader *)sc->frame_shm_map;
    uint64_t next_seq = atomic_load_explicit(&hdr->seq, memory_order_relaxed) + 1u;
    uint8_t *dst = sc->frame_shm_map + VG_FRAME_SHM_HEADER_BYTES +
                   (size_t)(next_seq & 1u) * (size_t)hdr->slot_bytes;
    const uint8_t *src = sc->staging_ptr;
    const size_t pixels = (size_t)sc->width * (size_t)sc->height;
    /* If sc->swap_rb is true, staging is RGBA; otherwise staging is BGRA. */
    if (sc->swap_rb) {
        for (size_t i = 0; i < pixels; i++) {
            dst[i * 3u + 0u] = src[i * 4u + 0u];
            dst[i * 3u + 1u] = src[i * 4u + 1u];
            dst[i * 3u + 2u] = src[i * 4u + 2u];
        }
    } else {
        for (size_t i = 0; i < pixels; i++) {
            dst[i * 3u + 0u] = src[i * 4u + 2u];
            dst[i * 3u + 1u] = src[i * 4u + 1u];
            dst[i * 3u + 2u] = src[i * 4u + 0u];
        }
    }
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    hdr->t_ns = (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
    atomic_store_explicit(&hdr->seq, next_seq, memory_order_release);
}

static void swapchain_destroy_shm(VgSwapchain *sc) {
    swapchain_destroy_frame_shm(sc);
    if (sc->shm_ready && sc->surf && sc->surf->conn) {
        xcb_shm_detach(sc->surf->conn, sc->shm_seg);
        xcb_flush(sc->surf->conn);
    }
    if (sc->shm_addr && sc->shm_addr != (void *)-1) {
        shmdt(sc->shm_addr);
        sc->shm_addr = NULL;
    }
    if (sc->shm_id >= 0) {
        shmctl(sc->shm_id, IPC_RMID, NULL);
        sc->shm_id = -1;
    }
    sc->shm_ready = false;
    free(sc->fallback_buf);
    sc->fallback_buf = NULL;
}

static void swapchain_init_shm(VgSwapchain *sc) {
    sc->shm_id = -1;
    sc->shm_addr = NULL;
    sc->shm_ready = false;
    sc->fallback_buf = NULL;

    if (!sc->surf || !sc->surf->conn) return;
    if (sc->surf->has_shm && !getenv("VG_WSI_NO_SHM")) {
        int id = shmget(IPC_PRIVATE, sc->staging_size, IPC_CREAT | 0600);
        if (id >= 0) {
            void *addr = shmat(id, NULL, 0);
            if (addr != (void *)-1) {
                xcb_shm_seg_t seg = xcb_generate_id(sc->surf->conn);
                xcb_void_cookie_t c = xcb_shm_attach_checked(sc->surf->conn, seg, (uint32_t)id, 0);
                xcb_generic_error_t *err = xcb_request_check(sc->surf->conn, c);
                if (!err) {
                    sc->shm_id = id;
                    sc->shm_addr = (uint8_t *)addr;
                    sc->shm_seg = seg;
                    sc->shm_ready = true;
                    /* Mark segment auto-remove once detached so we never leak SysV SHM. */
                    shmctl(id, IPC_RMID, NULL);
                    sc->shm_id = -1;
                    VG_LOG("Swapchain MIT-SHM attached (%zu bytes)", sc->staging_size);
                    return;
                }
                free(err);
                shmdt(addr);
            }
            shmctl(id, IPC_RMID, NULL);
        }
    }
    sc->fallback_buf = malloc(sc->staging_size);
    VG_LOG("Swapchain using xcb_put_image fallback (%zu bytes)", sc->staging_size);
}

static VKAPI_ATTR VkResult VKAPI_CALL vg_CreateSwapchainKHR(
    VkDevice device,
    const VkSwapchainCreateInfoKHR *pCreateInfo,
    const VkAllocationCallbacks *pAllocator,
    VkSwapchainKHR *pSwapchain
) {
    (void)pAllocator;
    DeviceData *d = find_device(device);
    if (!d || !d->inst) return VK_ERROR_INITIALIZATION_FAILED;

    VgSurface *surf = (VgSurface *)(uintptr_t)pCreateInfo->surface;
    if (!surf || surf->magic != VG_SURFACE_MAGIC) return VK_ERROR_SURFACE_LOST_KHR;

    uint32_t count = pCreateInfo->minImageCount;
    if (count < 2) count = 2;
    if (count > VG_MAX_SWAPCHAIN_IMAGES) count = VG_MAX_SWAPCHAIN_IMAGES;

    VgSwapchain *sc = calloc(1, sizeof(VgSwapchain));
    if (!sc) return VK_ERROR_OUT_OF_HOST_MEMORY;
    sc->magic = VG_SWAPCHAIN_MAGIC;
    sc->dev = d;
    sc->surf = surf;
    sc->width = pCreateInfo->imageExtent.width > 0 ? pCreateInfo->imageExtent.width : surf->width;
    sc->height = pCreateInfo->imageExtent.height > 0 ? pCreateInfo->imageExtent.height : surf->height;
    sc->format = pCreateInfo->imageFormat;
    sc->swap_rb = (sc->format == VK_FORMAT_R8G8B8A8_UNORM || sc->format == VK_FORMAT_R8G8B8A8_SRGB);
    sc->image_count = count;
    sc->staging_size = (size_t)sc->width * (size_t)sc->height * 4u;
    sc->shm_id = -1;
    sc->frame_shm_fd = -1;

    VkPhysicalDeviceMemoryProperties mem_props;
    d->inst->GetPhysicalDeviceMemoryProperties(d->phys_dev, &mem_props);

    /* Allocate real GPU DEVICE_LOCAL VkImages for the swapchain. */
    for (uint32_t i = 0; i < count; i++) {
        VkImageCreateInfo ici = {0};
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.flags = (pCreateInfo->flags & VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR)
                        ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT : 0;
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = sc->format;
        ici.extent.width = sc->width;
        ici.extent.height = sc->height;
        ici.extent.depth = 1;
        ici.mipLevels = 1;
        ici.arrayLayers = pCreateInfo->imageArrayLayers > 0 ? pCreateInfo->imageArrayLayers : 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = pCreateInfo->imageUsage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        ici.sharingMode = pCreateInfo->imageSharingMode;
        ici.queueFamilyIndexCount = pCreateInfo->queueFamilyIndexCount;
        ici.pQueueFamilyIndices = pCreateInfo->pQueueFamilyIndices;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

        VkResult r = d->CreateImage(device, &ici, NULL, &sc->images[i]);
        if (r != VK_SUCCESS) goto fail;

        VkMemoryRequirements req;
        d->GetImageMemoryRequirements(device, sc->images[i], &req);
        uint32_t mtype = find_memory_type(&mem_props, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mtype == UINT32_MAX) mtype = find_memory_type(&mem_props, req.memoryTypeBits, 0);

        VkMemoryAllocateInfo mai = {0};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = mtype;
        r = d->AllocateMemory(device, &mai, NULL, &sc->memories[i]);
        if (r != VK_SUCCESS) goto fail;
        r = d->BindImageMemory(device, sc->images[i], sc->memories[i], 0);
        if (r != VK_SUCCESS) goto fail;
    }

    /* Allocate persistently-mapped host-visible staging buffer for GPU -> CPU readback. */
    VkBufferCreateInfo bci = {0};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = sc->staging_size;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (d->CreateBuffer(device, &bci, NULL, &sc->staging_buf) != VK_SUCCESS) goto fail;

    VkMemoryRequirements breq;
    d->GetBufferMemoryRequirements(device, sc->staging_buf, &breq);
    uint32_t bmtype = find_memory_type(
        &mem_props,
        breq.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
            VK_MEMORY_PROPERTY_HOST_CACHED_BIT
    );
    if (bmtype == UINT32_MAX) {
        bmtype = find_memory_type(
            &mem_props,
            breq.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
        );
    }
    if (bmtype == UINT32_MAX) goto fail;

    VkMemoryAllocateInfo bmai = {0};
    bmai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    bmai.allocationSize = breq.size;
    bmai.memoryTypeIndex = bmtype;
    if (d->AllocateMemory(device, &bmai, NULL, &sc->staging_mem) != VK_SUCCESS) goto fail;
    if (d->BindBufferMemory(device, sc->staging_buf, sc->staging_mem, 0) != VK_SUCCESS) goto fail;
    if (d->MapMemory(device, sc->staging_mem, 0, sc->staging_size, 0, (void **)&sc->staging_ptr) != VK_SUCCESS) {
        goto fail;
    }

    swapchain_init_shm(sc);
    swapchain_init_frame_shm(sc);

    *pSwapchain = (VkSwapchainKHR)(uintptr_t)sc;
    VG_LOG("Created swapchain=%p %ux%u fmt=%d images=%u",
           (void *)sc, sc->width, sc->height, (int)sc->format, sc->image_count);
    return VK_SUCCESS;

fail:
    for (uint32_t i = 0; i < count; i++) {
        if (sc->images[i]) d->DestroyImage(device, sc->images[i], NULL);
        if (sc->memories[i]) d->FreeMemory(device, sc->memories[i], NULL);
    }
    if (sc->staging_buf) d->DestroyBuffer(device, sc->staging_buf, NULL);
    if (sc->staging_mem) d->FreeMemory(device, sc->staging_mem, NULL);
    swapchain_destroy_shm(sc);
    free(sc);
    return VK_ERROR_OUT_OF_DEVICE_MEMORY;
}

static VKAPI_ATTR void VKAPI_CALL vg_DestroySwapchainKHR(
    VkDevice device,
    VkSwapchainKHR swapchain,
    const VkAllocationCallbacks *pAllocator
) {
    (void)pAllocator;
    if (!swapchain) return;
    DeviceData *d = find_device(device);
    VgSwapchain *sc = (VgSwapchain *)(uintptr_t)swapchain;
    if (sc->magic != VG_SWAPCHAIN_MAGIC) return;

    if (d) {
        if (d->DeviceWaitIdle) d->DeviceWaitIdle(device);
        if (sc->copy_fence) d->DestroyFence(device, sc->copy_fence, NULL);
        if (sc->cmd_pool) d->DestroyCommandPool(device, sc->cmd_pool, NULL);
        if (sc->staging_ptr) d->UnmapMemory(device, sc->staging_mem);
        if (sc->staging_buf) d->DestroyBuffer(device, sc->staging_buf, NULL);
        if (sc->staging_mem) d->FreeMemory(device, sc->staging_mem, NULL);
        for (uint32_t i = 0; i < sc->image_count; i++) {
            if (sc->images[i]) d->DestroyImage(device, sc->images[i], NULL);
            if (sc->memories[i]) d->FreeMemory(device, sc->memories[i], NULL);
        }
    }
    swapchain_destroy_shm(sc);
    sc->magic = 0;
    free(sc);
}

static VKAPI_ATTR VkResult VKAPI_CALL vg_GetSwapchainImagesKHR(
    VkDevice device,
    VkSwapchainKHR swapchain,
    uint32_t *pSwapchainImageCount,
    VkImage *pSwapchainImages
) {
    (void)device;
    VgSwapchain *sc = (VgSwapchain *)(uintptr_t)swapchain;
    if (!sc || sc->magic != VG_SWAPCHAIN_MAGIC) return VK_ERROR_SURFACE_LOST_KHR;
    if (!pSwapchainImages) {
        *pSwapchainImageCount = sc->image_count;
        return VK_SUCCESS;
    }
    uint32_t n = *pSwapchainImageCount < sc->image_count ? *pSwapchainImageCount : sc->image_count;
    memcpy(pSwapchainImages, sc->images, n * sizeof(VkImage));
    *pSwapchainImageCount = n;
    return n < sc->image_count ? VK_INCOMPLETE : VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL vg_AcquireNextImageKHR(
    VkDevice device,
    VkSwapchainKHR swapchain,
    uint64_t timeout,
    VkSemaphore semaphore,
    VkFence fence,
    uint32_t *pImageIndex
) {
    (void)timeout;
    DeviceData *d = find_device(device);
    VgSwapchain *sc = (VgSwapchain *)(uintptr_t)swapchain;
    if (!d || !sc || sc->magic != VG_SWAPCHAIN_MAGIC) return VK_ERROR_SURFACE_LOST_KHR;

    *pImageIndex = sc->next_image;
    sc->next_image = (sc->next_image + 1) % sc->image_count;

    /* Signal the app's acquire semaphore and/or fence cleanly via an empty queue submit. */
    if ((semaphore != VK_NULL_HANDLE || fence != VK_NULL_HANDLE) && d->default_queue) {
        VkSubmitInfo si = {0};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        if (semaphore != VK_NULL_HANDLE) {
            si.signalSemaphoreCount = 1;
            si.pSignalSemaphores = &semaphore;
        }
        VkResult r = d->QueueSubmit(d->default_queue, 1, &si, fence);
        if (r != VK_SUCCESS) return r;
    }
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL vg_AcquireNextImage2KHR(
    VkDevice device,
    const VkAcquireNextImageInfoKHR *pAcquireInfo,
    uint32_t *pImageIndex
) {
    return vg_AcquireNextImageKHR(
        device,
        pAcquireInfo->swapchain,
        pAcquireInfo->timeout,
        pAcquireInfo->semaphore,
        pAcquireInfo->fence,
        pImageIndex
    );
}

static VkResult ensure_transfer_resources(VgSwapchain *sc, VkQueue queue) {
    DeviceData *d = sc->dev;
    uint32_t fam = find_queue_family(d, queue);
    if (sc->transfer_ready && sc->transfer_family == fam) return VK_SUCCESS;

    if (sc->copy_fence) d->DestroyFence(d->device, sc->copy_fence, NULL);
    if (sc->cmd_pool) d->DestroyCommandPool(d->device, sc->cmd_pool, NULL);

    VkCommandPoolCreateInfo pci = {0};
    pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = fam;
    VkResult r = d->CreateCommandPool(d->device, &pci, NULL, &sc->cmd_pool);
    if (r != VK_SUCCESS) return r;

    VkCommandBufferAllocateInfo cbai = {0};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = sc->cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    r = d->AllocateCommandBuffers(d->device, &cbai, &sc->cmd_buf);
    if (r != VK_SUCCESS) return r;

    VkFenceCreateInfo fci = {0};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    r = d->CreateFence(d->device, &fci, NULL, &sc->copy_fence);
    if (r != VK_SUCCESS) return r;

    sc->transfer_family = fam;
    sc->transfer_ready = true;
    return VK_SUCCESS;
}

static void copy_pixels_to_bgra(uint8_t *dst, const uint8_t *src, size_t nbytes, bool swap_rb) {
    if (!swap_rb) {
        memcpy(dst, src, nbytes);
        return;
    }
    const uint32_t *s = (const uint32_t *)src;
    uint32_t *d = (uint32_t *)dst;
    size_t npix = nbytes / 4;
    for (size_t i = 0; i < npix; i++) {
        uint32_t px = s[i];
        d[i] = (px & 0x0000FF00u) | ((px & 0x000000FFu) << 16) | ((px & 0x00FF0000u) >> 16) | 0xFF000000u;
    }
}

static void blit_swapchain_to_x11(VgSwapchain *sc) {
    VgSurface *s = sc->surf;
    if (!s || !s->conn || !s->window) return;

    if (sc->shm_ready && sc->shm_addr) {
        copy_pixels_to_bgra(sc->shm_addr, sc->staging_ptr, sc->staging_size, sc->swap_rb);
        xcb_shm_put_image(
            s->conn,
            s->window,
            s->gc,
            (uint16_t)sc->width,
            (uint16_t)sc->height,
            0, 0,
            (uint16_t)sc->width,
            (uint16_t)sc->height,
            0, 0,
            s->depth,
            XCB_IMAGE_FORMAT_Z_PIXMAP,
            0,
            sc->shm_seg,
            0
        );
        xcb_flush(s->conn);
        return;
    }

    /* Chunked xcb_put_image fallback (~32 rows per request to stay well under max request size). */
    const uint8_t *pixels = sc->staging_ptr;
    if (sc->swap_rb && sc->fallback_buf) {
        copy_pixels_to_bgra(sc->fallback_buf, sc->staging_ptr, sc->staging_size, true);
        pixels = sc->fallback_buf;
    }
    const uint32_t stride = sc->width * 4u;
    const uint32_t rows_per_chunk = 32;
    for (uint32_t y = 0; y < sc->height; y += rows_per_chunk) {
        uint32_t h = (y + rows_per_chunk <= sc->height) ? rows_per_chunk : (sc->height - y);
        xcb_put_image(
            s->conn,
            XCB_IMAGE_FORMAT_Z_PIXMAP,
            s->window,
            s->gc,
            (uint16_t)sc->width,
            (uint16_t)h,
            0,
            (int16_t)y,
            0,
            s->depth,
            h * stride,
            pixels + (size_t)y * stride
        );
    }
    xcb_flush(s->conn);
}

static VKAPI_ATTR VkResult VKAPI_CALL vg_QueuePresentKHR(
    VkQueue queue,
    const VkPresentInfoKHR *pPresentInfo
) {
    DeviceData *d = find_device(queue);
    if (!d || !pPresentInfo) return VK_ERROR_DEVICE_LOST;

    VkResult overall = VK_SUCCESS;
    for (uint32_t i = 0; i < pPresentInfo->swapchainCount; i++) {
        VgSwapchain *sc = (VgSwapchain *)(uintptr_t)pPresentInfo->pSwapchains[i];
        uint32_t img_idx = pPresentInfo->pImageIndices[i];
        if (!sc || sc->magic != VG_SWAPCHAIN_MAGIC || img_idx >= sc->image_count) {
            if (pPresentInfo->pResults) pPresentInfo->pResults[i] = VK_ERROR_SURFACE_LOST_KHR;
            overall = VK_ERROR_SURFACE_LOST_KHR;
            continue;
        }

        VkResult r = ensure_transfer_resources(sc, queue);
        if (r != VK_SUCCESS) {
            if (pPresentInfo->pResults) pPresentInfo->pResults[i] = r;
            overall = r;
            continue;
        }

        d->ResetFences(d->device, 1, &sc->copy_fence);
        d->ResetCommandBuffer(sc->cmd_buf, 0);

        VkCommandBufferBeginInfo bi = {0};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        d->BeginCommandBuffer(sc->cmd_buf, &bi);

        VkImageMemoryBarrier to_src = {0};
        to_src.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        to_src.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        to_src.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        to_src.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        to_src.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        to_src.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_src.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_src.image = sc->images[img_idx];
        to_src.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        to_src.subresourceRange.levelCount = 1;
        to_src.subresourceRange.layerCount = 1;

        d->CmdPipelineBarrier(
            sc->cmd_buf,
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 0, NULL, 0, NULL, 1, &to_src
        );

        VkBufferImageCopy region = {0};
        region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        region.imageSubresource.layerCount = 1;
        region.imageExtent.width = sc->width;
        region.imageExtent.height = sc->height;
        region.imageExtent.depth = 1;
        d->CmdCopyImageToBuffer(
            sc->cmd_buf,
            sc->images[img_idx],
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            sc->staging_buf,
            1,
            &region
        );

        VkImageMemoryBarrier to_gen = to_src;
        to_gen.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        to_gen.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        to_gen.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        to_gen.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        d->CmdPipelineBarrier(
            sc->cmd_buf,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            0, 0, NULL, 0, NULL, 1, &to_gen
        );
        d->EndCommandBuffer(sc->cmd_buf);

        VkPipelineStageFlags wait_stages[16];
        uint32_t wcount = (i == 0) ? pPresentInfo->waitSemaphoreCount : 0;
        if (wcount > 16) wcount = 16;
        for (uint32_t w = 0; w < wcount; w++) {
            wait_stages[w] = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        }

        VkSubmitInfo si = {0};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.waitSemaphoreCount = wcount;
        si.pWaitSemaphores = (wcount > 0) ? pPresentInfo->pWaitSemaphores : NULL;
        si.pWaitDstStageMask = (wcount > 0) ? wait_stages : NULL;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &sc->cmd_buf;

        r = d->QueueSubmit(queue, 1, &si, sc->copy_fence);
        if (r == VK_SUCCESS) {
            r = d->WaitForFences(d->device, 1, &sc->copy_fence, VK_TRUE, UINT64_MAX);
        }
        if (r == VK_SUCCESS) {
            static int present_count = 0;
            present_count++;
            if (present_count <= 3) {
                uint32_t mid = (sc->height / 2) * sc->width + (sc->width / 2);
                const uint8_t *p = sc->staging_ptr + (size_t)mid * 4u;
                VG_LOG("Present #%d idx=%u %ux%u center_px=(%u,%u,%u,%u) shm=%d",
                       present_count, img_idx, sc->width, sc->height,
                       p[0], p[1], p[2], p[3], sc->shm_ready);
            }
            publish_swapchain_frame_shm(sc);
            if (!getenv("VG_WSI_SKIP_X11_BLIT")) {
                blit_swapchain_to_x11(sc);
            }
        }
        if (pPresentInfo->pResults) pPresentInfo->pResults[i] = r;
        if (r != VK_SUCCESS) overall = r;
    }
    return overall;
}

static VKAPI_ATTR VkResult VKAPI_CALL vg_GetDeviceGroupPresentCapabilitiesKHR(
    VkDevice device,
    VkDeviceGroupPresentCapabilitiesKHR *pCaps
) {
    (void)device;
    memset(pCaps, 0, sizeof(*pCaps));
    pCaps->sType = VK_STRUCTURE_TYPE_DEVICE_GROUP_PRESENT_CAPABILITIES_KHR;
    pCaps->presentMask[0] = 1;
    pCaps->modes = VK_DEVICE_GROUP_PRESENT_MODE_LOCAL_BIT_KHR;
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL vg_GetDeviceGroupSurfacePresentModesKHR(
    VkDevice device,
    VkSurfaceKHR surface,
    VkDeviceGroupPresentModeFlagsKHR *pModes
) {
    (void)device;
    (void)surface;
    *pModes = VK_DEVICE_GROUP_PRESENT_MODE_LOCAL_BIT_KHR;
    return VK_SUCCESS;
}

/* -------------------------------------------------------------------------- */
/* Layer Dispatch Entrypoints                                                 */
/* -------------------------------------------------------------------------- */

VK_LAYER_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vg_GetDeviceProcAddr(
    VkDevice device,
    const char *pName
) {
#define MATCH(fn) if (strcmp(pName, "vk" #fn) == 0) return (PFN_vkVoidFunction)vg_##fn
    MATCH(GetDeviceProcAddr);
    MATCH(DestroyDevice);
    MATCH(GetDeviceQueue);
    MATCH(GetDeviceQueue2);
    MATCH(CreateRenderPass);
    MATCH(CreateRenderPass2);
    MATCH(CreateRenderPass2KHR);
    MATCH(CmdPipelineBarrier);
    MATCH(CmdPipelineBarrier2);
    MATCH(CmdPipelineBarrier2KHR);
    MATCH(CreateSwapchainKHR);
    MATCH(DestroySwapchainKHR);
    MATCH(GetSwapchainImagesKHR);
    MATCH(AcquireNextImageKHR);
    MATCH(AcquireNextImage2KHR);
    MATCH(QueuePresentKHR);
    MATCH(GetDeviceGroupPresentCapabilitiesKHR);
    MATCH(GetDeviceGroupSurfacePresentModesKHR);
#undef MATCH

    DeviceData *d = find_device(device);
    if (!d || !d->gdpa) return NULL;
    return d->gdpa(device, pName);
}

VK_LAYER_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vg_GetInstanceProcAddr(
    VkInstance instance,
    const char *pName
) {
#define MATCH(fn) if (strcmp(pName, "vk" #fn) == 0) return (PFN_vkVoidFunction)vg_##fn
    MATCH(GetInstanceProcAddr);
    MATCH(GetDeviceProcAddr);
    MATCH(EnumerateInstanceExtensionProperties);
    MATCH(EnumerateDeviceExtensionProperties);
    MATCH(CreateInstance);
    MATCH(DestroyInstance);
    MATCH(CreateDevice);
    MATCH(CreateXcbSurfaceKHR);
    MATCH(CreateXlibSurfaceKHR);
    MATCH(DestroySurfaceKHR);
    MATCH(GetPhysicalDeviceXcbPresentationSupportKHR);
    MATCH(GetPhysicalDeviceXlibPresentationSupportKHR);
    MATCH(GetPhysicalDeviceSurfaceSupportKHR);
    MATCH(GetPhysicalDeviceSurfaceCapabilitiesKHR);
    MATCH(GetPhysicalDeviceSurfaceCapabilities2KHR);
    MATCH(GetPhysicalDeviceSurfaceFormatsKHR);
    MATCH(GetPhysicalDeviceSurfaceFormats2KHR);
    MATCH(GetPhysicalDeviceSurfacePresentModesKHR);
#undef MATCH

    if (!instance) return NULL;
    InstanceData *d = find_instance(instance);
    if (!d || !d->gipa) return NULL;
    return d->gipa(instance, pName);
}

VK_LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL vg_NegotiateLoaderLayerInterfaceVersion(
    VkNegotiateLayerInterface *pVersionStruct
) {
    if (!pVersionStruct || pVersionStruct->sType != LAYER_NEGOTIATE_INTERFACE_STRUCT) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pVersionStruct->loaderLayerInterfaceVersion >= 2) {
        pVersionStruct->loaderLayerInterfaceVersion = 2;
        pVersionStruct->pfnGetInstanceProcAddr = vg_GetInstanceProcAddr;
        pVersionStruct->pfnGetDeviceProcAddr = vg_GetDeviceProcAddr;
        pVersionStruct->pfnGetPhysicalDeviceProcAddr = NULL;
    }
    return VK_SUCCESS;
}
