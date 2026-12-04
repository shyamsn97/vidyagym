/* A Windows Direct3D 11 smoke-test program: prints the DXGI adapter and feature level,
 * clears the window through a cycling colour for N seconds (default 15), then exits 0.
 * Builds as 64-bit (x86_64-w64-mingw32-gcc) or 32-bit (i686-w64-mingw32-gcc). */
#define COBJMACROS
#include <windows.h>
#include <d3d11.h>
#include <dxgi.h>
#include <stdio.h>
#include <stdlib.h>

static LRESULT CALLBACK proc(HWND w, UINT m, WPARAM a, LPARAM b) {
    if (m == WM_DESTROY) {
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcA(w, m, a, b);
}

int main(int argc, char **argv) {
    DWORD duration_ms = 15000;
    if (argc > 1) {
        int sec = atoi(argv[1]);
        if (sec > 0 && sec <= 120) {
            duration_ms = (DWORD)(sec * 1000);
        }
    }

    WNDCLASSA wc = {0, proc, 0, 0, GetModuleHandleA(NULL), 0, 0, 0, 0, "d3dtest"};
    RegisterClassA(&wc);
    HWND hwnd = CreateWindowA(
        "d3dtest",
        "d3dtest",
        WS_OVERLAPPEDWINDOW | WS_VISIBLE,
        40, 40, 640, 480,
        0, 0, wc.hInstance, 0
    );
    ShowWindow(hwnd, SW_SHOW);
    UpdateWindow(hwnd);

    DXGI_SWAP_CHAIN_DESC sd = {0};
    sd.BufferCount = 2;
    sd.BufferDesc.Width = 640;
    sd.BufferDesc.Height = 480;
    sd.BufferDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.OutputWindow = hwnd;
    sd.SampleDesc.Count = 1;
    sd.Windowed = TRUE;

    IDXGISwapChain *swap;
    ID3D11Device *dev;
    ID3D11DeviceContext *ctx;
    HRESULT hr = D3D11CreateDeviceAndSwapChain(
        NULL, D3D_DRIVER_TYPE_HARDWARE, NULL, 0, NULL, 0,
        D3D11_SDK_VERSION, &sd, &swap, &dev, NULL, &ctx
    );
    if (FAILED(hr)) {
        printf("D3D11CreateDeviceAndSwapChain failed 0x%lx\n", (unsigned long)hr);
        fflush(stdout);
        return 1;
    }

    IDXGIDevice *dxgi;
    IDXGIAdapter *adapter;
    DXGI_ADAPTER_DESC desc;
    ID3D11Device_QueryInterface(dev, &IID_IDXGIDevice, (void **)&dxgi);
    IDXGIDevice_GetAdapter(dxgi, &adapter);
    IDXGIAdapter_GetDesc(adapter, &desc);
    printf("ADAPTER %ls feature level 0x%x\n", desc.Description, ID3D11Device_GetFeatureLevel(dev));
    fflush(stdout);

    ID3D11Texture2D *back;
    ID3D11RenderTargetView *rtv;
    IDXGISwapChain_GetBuffer(swap, 0, &IID_ID3D11Texture2D, (void **)&back);
    ID3D11Device_CreateRenderTargetView(dev, (ID3D11Resource *)back, NULL, &rtv);

    DWORD start = GetTickCount();
    int frames = 0;
    while (GetTickCount() - start < duration_ms) {
        MSG msg;
        while (PeekMessageA(&msg, 0, 0, 0, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageA(&msg);
        }
        float t = (GetTickCount() - start) / 1000.0f;
        float colour[4] = {0.9f, 0.35f + 0.35f * (t - (int)t), 0.15f, 1.0f};
        ID3D11DeviceContext_ClearRenderTargetView(ctx, rtv, colour);
        IDXGISwapChain_Present(swap, 1, 0);
        if (frames == 0) {
            printf("PRESENT_READY\n");
            fflush(stdout);
        }
        frames++;
    }
    printf("frames %d in %lu ms\n", frames, (unsigned long)duration_ms);
    fflush(stdout);
    return 0;
}
