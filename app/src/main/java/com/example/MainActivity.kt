package com.example

import android.Manifest
import android.annotation.SuppressLint
import android.app.Activity
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color as AndroidColor
import android.net.Uri
import android.os.Bundle
import android.provider.Settings
import android.util.Base64
import android.view.View
import android.view.ViewGroup
import android.view.WindowManager
import android.webkit.ConsoleMessage
import android.webkit.JavascriptInterface
import android.webkit.PermissionRequest
import android.webkit.ValueCallback
import android.webkit.WebChromeClient
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import android.webkit.WebSettings
import android.webkit.WebView
import android.webkit.WebViewClient
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.ActivityResultLauncher
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CameraAlt
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.Memory
import androidx.compose.material.icons.filled.Mic
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material.icons.outlined.RadioButtonUnchecked
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.webkit.WebViewAssetLoader
import com.example.ui.theme.MyApplicationTheme
import java.io.IOException

class MainActivity : ComponentActivity() {

    companion object {
        private const val ASSET_ORIGIN = "https://appassets.androidplatform.net"
        private const val STUDIO_ENTRY_URL = "$ASSET_ORIGIN/assets/index.html"
        private val REQUIRED_PERMISSIONS = arrayOf(
            Manifest.permission.CAMERA,
            Manifest.permission.RECORD_AUDIO,
        )
    }

    private var webViewRef: WebView? = null
    private var filePathCallback: ValueCallback<Array<Uri>>? = null
    private var pendingExportBytes: ByteArray? = null

    private var cameraGranted by mutableStateOf(false)
    private var audioGranted by mutableStateOf(false)
    private var permissionRequestedOnce by mutableStateOf(false)
    private var studioLaunched by mutableStateOf(false)
    private var keepScreenOnState by mutableStateOf(false)

    private lateinit var permissionLauncher: ActivityResultLauncher<Array<String>>
    private lateinit var fileChooserLauncher: ActivityResultLauncher<Intent>
    private lateinit var exportDocumentLauncher: ActivityResultLauncher<Intent>

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.dark(AndroidColor.TRANSPARENT),
            navigationBarStyle = SystemBarStyle.dark(AndroidColor.TRANSPARENT),
        )

        refreshPermissionStates()
        if (cameraGranted && audioGranted) {
            studioLaunched = true
        }

        permissionLauncher = registerForActivityResult(
            ActivityResultContracts.RequestMultiplePermissions()
        ) { results ->
            permissionRequestedOnce = true
            cameraGranted = results[Manifest.permission.CAMERA] ?: hasPermission(Manifest.permission.CAMERA)
            audioGranted = results[Manifest.permission.RECORD_AUDIO] ?: hasPermission(Manifest.permission.RECORD_AUDIO)

            if (cameraGranted && audioGranted) {
                studioLaunched = true
            }
            notifyWebPermissionStatus()
        }

        fileChooserLauncher = registerForActivityResult(
            ActivityResultContracts.StartActivityForResult()
        ) { result ->
            val callback = filePathCallback
            filePathCallback = null
            if (callback == null) return@registerForActivityResult

            if (result.resultCode != Activity.RESULT_OK || result.data == null) {
                callback.onReceiveValue(null)
                return@registerForActivityResult
            }

            val intentData = result.data
            val uris = mutableListOf<Uri>()
            val clipData = intentData?.clipData
            if (clipData != null) {
                for (i in 0 until clipData.itemCount) {
                    clipData.getItemAt(i)?.uri?.let { uris.add(it) }
                }
            } else {
                intentData?.data?.let { uris.add(it) }
            }

            callback.onReceiveValue(if (uris.isNotEmpty()) uris.toTypedArray() else null)
        }

        exportDocumentLauncher = registerForActivityResult(
            ActivityResultContracts.StartActivityForResult()
        ) { result ->
            val bytes = pendingExportBytes
            pendingExportBytes = null
            if (result.resultCode == Activity.RESULT_OK && result.data?.data != null && bytes != null) {
                val uri = result.data!!.data!!
                try {
                    contentResolver.openOutputStream(uri)?.use { stream ->
                        stream.write(bytes)
                        stream.flush()
                    }
                    dispatchExportResult(true, "Model exported successfully")
                } catch (e: IOException) {
                    dispatchExportResult(false, "Failed to write file: ${e.localizedMessage}")
                }
            } else {
                dispatchExportResult(false, "Export cancelled")
            }
        }

        setContent {
            MyApplicationTheme {
                Surface(
                    modifier = Modifier.fillMaxSize(),
                    color = MaterialTheme.colorScheme.background,
                ) {
                    if (studioLaunched) {
                        StudioWebViewHost()
                    } else {
                        LaunchedEffect(Unit) {
                            if (!permissionRequestedOnce && !(cameraGranted && audioGranted)) {
                                permissionRequestedOnce = true
                                permissionLauncher.launch(REQUIRED_PERMISSIONS)
                            }
                        }
                        PermissionGateScreen(
                            cameraGranted = cameraGranted,
                            audioGranted = audioGranted,
                            hasRequestedOnce = permissionRequestedOnce,
                            onRequestPermissions = {
                                permissionLauncher.launch(REQUIRED_PERMISSIONS)
                            },
                            onOpenSettings = {
                                val intent = Intent(
                                    Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
                                    Uri.fromParts("package", packageName, null),
                                )
                                startActivity(intent)
                            },
                            onContinueLimited = {
                                studioLaunched = true
                            },
                        )
                    }
                }
            }
        }
    }

    override fun onResume() {
        super.onResume()
        refreshPermissionStates()
        if (cameraGranted && audioGranted && !studioLaunched) {
            studioLaunched = true
        }
        webViewRef?.onResume()
        notifyWebPermissionStatus()
    }

    override fun onPause() {
        webViewRef?.onPause()
        super.onPause()
    }

    override fun onDestroy() {
        filePathCallback?.onReceiveValue(null)
        filePathCallback = null
        webViewRef?.apply {
            stopLoading()
            removeJavascriptInterface("PocketTrainerBridge")
            destroy()
        }
        webViewRef = null
        super.onDestroy()
    }

    private fun hasPermission(permission: String): Boolean {
        return ContextCompat.checkSelfPermission(this, permission) == PackageManager.PERMISSION_GRANTED
    }

    private fun refreshPermissionStates() {
        cameraGranted = hasPermission(Manifest.permission.CAMERA)
        audioGranted = hasPermission(Manifest.permission.RECORD_AUDIO)
    }

    private fun notifyWebPermissionStatus() {
        val wv = webViewRef ?: return
        val js = "window.__onAndroidPermissionUpdate && window.__onAndroidPermissionUpdate(${cameraGranted}, ${audioGranted});"
        wv.post { wv.evaluateJavascript(js, null) }
    }

    private fun dispatchExportResult(success: Boolean, message: String) {
        val wv = webViewRef ?: return
        val escaped = message.replace("\\", "\\\\").replace("'", "\\'")
        wv.post {
            wv.evaluateJavascript(
                "window.__onAndroidExportResult && window.__onAndroidExportResult($success, '$escaped');",
                null,
            )
        }
    }

    private fun updateKeepScreenOn(enabled: Boolean) {
        runOnUiThread {
            keepScreenOnState = enabled
            if (enabled) {
                window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
            } else {
                window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
            }
        }
    }

    @SuppressLint("SetJavaScriptEnabled")
    @Composable
    private fun StudioWebViewHost() {
        BackHandler(enabled = true) {
            val wv = webViewRef
            if (wv != null) {
                wv.evaluateJavascript(
                    "(function(){ return window.__handleAndroidBack ? window.__handleAndroidBack() : false; })()"
                ) { handled ->
                    if (handled != "true") {
                        if (wv.canGoBack()) {
                            wv.goBack()
                        } else {
                            moveTaskToBack(true)
                        }
                    }
                }
            } else {
                moveTaskToBack(true)
            }
        }

        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(MaterialTheme.colorScheme.background)
                .windowInsetsPadding(WindowInsets.safeDrawing),
        ) {
            AndroidView(
                modifier = Modifier
                    .fillMaxSize()
                    .testTag("studio_webview"),
                factory = { context ->
                    val assetLoader = WebViewAssetLoader.Builder()
                        .addPathHandler("/assets/", WebViewAssetLoader.AssetsPathHandler(context))
                        .build()

                    WebView(context).apply {
                        layoutParams = ViewGroup.LayoutParams(
                            ViewGroup.LayoutParams.MATCH_PARENT,
                            ViewGroup.LayoutParams.MATCH_PARENT,
                        )
                        setBackgroundColor(AndroidColor.parseColor("#090E1A"))
                        setLayerType(View.LAYER_TYPE_HARDWARE, null)

                        settings.apply {
                            javaScriptEnabled = true
                            domStorageEnabled = true
                            databaseEnabled = true
                            mediaPlaybackRequiresUserGesture = false
                            allowFileAccess = false
                            allowContentAccess = true
                            cacheMode = WebSettings.LOAD_DEFAULT
                            mixedContentMode = WebSettings.MIXED_CONTENT_NEVER_ALLOW
                            useWideViewPort = true
                            loadWithOverviewMode = true
                            setSupportZoom(false)
                            builtInZoomControls = false
                            displayZoomControls = false
                        }

                        addJavascriptInterface(PocketTrainerBridge(), "PocketTrainerBridge")

                        webViewClient = object : WebViewClient() {
                            override fun shouldInterceptRequest(
                                view: WebView,
                                request: WebResourceRequest,
                            ): WebResourceResponse? {
                                return assetLoader.shouldInterceptRequest(request.url)
                            }
                        }

                        webChromeClient = object : WebChromeClient() {
                            override fun onPermissionRequest(request: PermissionRequest) {
                                runOnUiThread {
                                    val origin = request.origin?.toString().orEmpty()
                                    if (!origin.startsWith(ASSET_ORIGIN)) {
                                        request.deny()
                                        return@runOnUiThread
                                    }

                                    refreshPermissionStates()
                                    val grantedResources = mutableListOf<String>()
                                    for (res in request.resources) {
                                        when (res) {
                                            PermissionRequest.RESOURCE_VIDEO_CAPTURE -> {
                                                if (cameraGranted) grantedResources.add(res)
                                            }
                                            PermissionRequest.RESOURCE_AUDIO_CAPTURE -> {
                                                if (audioGranted) grantedResources.add(res)
                                            }
                                        }
                                    }

                                    if (grantedResources.isNotEmpty()) {
                                        request.grant(grantedResources.toTypedArray())
                                    } else {
                                        request.deny()
                                    }
                                }
                            }

                            override fun onShowFileChooser(
                                webView: WebView,
                                filePathCallback: ValueCallback<Array<Uri>>,
                                fileChooserParams: FileChooserParams,
                            ): Boolean {
                                this@MainActivity.filePathCallback?.onReceiveValue(null)
                                this@MainActivity.filePathCallback = filePathCallback

                                val rawTypes = fileChooserParams.acceptTypes
                                    ?.filter { it.isNotBlank() }
                                    ?.flatMap { it.split(",") }
                                    ?.map { it.trim() }
                                    ?.filter { it.isNotBlank() }
                                    .orEmpty()

                                val normalizedMimeTypes = rawTypes.mapNotNull { token ->
                                    when {
                                        token.contains("/") -> token
                                        token.equals(".json", ignoreCase = true) -> "application/json"
                                        token.equals(".zip", ignoreCase = true) -> "application/zip"
                                        token.equals(".wav", ignoreCase = true) -> "audio/wav"
                                        token.equals(".mp3", ignoreCase = true) -> "audio/mpeg"
                                        token.equals(".m4a", ignoreCase = true) -> "audio/mp4"
                                        token.equals(".mp4", ignoreCase = true) -> "video/mp4"
                                        else -> null
                                    }
                                }.distinct()

                                val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
                                    addCategory(Intent.CATEGORY_OPENABLE)
                                    val allowMultiple = fileChooserParams.mode == FileChooserParams.MODE_OPEN_MULTIPLE
                                    putExtra(Intent.EXTRA_ALLOW_MULTIPLE, allowMultiple)
                                    when {
                                        normalizedMimeTypes.isEmpty() -> type = "*/*"
                                        normalizedMimeTypes.size == 1 -> type = normalizedMimeTypes.first()
                                        else -> {
                                            type = "*/*"
                                            putExtra(Intent.EXTRA_MIME_TYPES, normalizedMimeTypes.toTypedArray())
                                        }
                                    }
                                }

                                return try {
                                    fileChooserLauncher.launch(intent)
                                    true
                                } catch (_: Exception) {
                                    this@MainActivity.filePathCallback?.onReceiveValue(null)
                                    this@MainActivity.filePathCallback = null
                                    false
                                }
                            }

                            override fun onConsoleMessage(consoleMessage: ConsoleMessage): Boolean {
                                return super.onConsoleMessage(consoleMessage)
                            }
                        }

                        webViewRef = this
                        loadUrl(STUDIO_ENTRY_URL)
                    }
                },
            )
        }
    }

    inner class PocketTrainerBridge {
        @JavascriptInterface
        fun setKeepScreenOn(enabled: Boolean) {
            updateKeepScreenOn(enabled)
        }

        @JavascriptInterface
        fun isKeepScreenOn(): Boolean {
            return keepScreenOnState
        }

        @JavascriptInterface
        fun getPermissionStatus(): String {
            refreshPermissionStates()
            return """{"camera":$cameraGranted,"audio":$audioGranted}"""
        }

        @JavascriptInterface
        fun requestHardwarePermissions() {
            runOnUiThread {
                permissionLauncher.launch(REQUIRED_PERMISSIONS)
            }
        }

        @JavascriptInterface
        fun saveExportedFile(filename: String, mimeType: String, base64Content: String) {
            runOnUiThread {
                try {
                    val decoded = Base64.decode(base64Content, Base64.DEFAULT)
                    pendingExportBytes = decoded
                    val safeName = filename.ifBlank { "pocket-trainer-model.json" }
                    val safeMime = mimeType.ifBlank { "application/octet-stream" }
                    val createIntent = Intent(Intent.ACTION_CREATE_DOCUMENT).apply {
                        addCategory(Intent.CATEGORY_OPENABLE)
                        type = safeMime
                        putExtra(Intent.EXTRA_TITLE, safeName)
                    }
                    exportDocumentLauncher.launch(createIntent)
                } catch (e: Exception) {
                    pendingExportBytes = null
                    dispatchExportResult(false, "Export failed: ${e.localizedMessage}")
                }
            }
        }
    }
}

@Composable
private fun PermissionGateScreen(
    cameraGranted: Boolean,
    audioGranted: Boolean,
    hasRequestedOnce: Boolean,
    onRequestPermissions: () -> Unit,
    onOpenSettings: () -> Unit,
    onContinueLimited: () -> Unit,
) {
    val bgBrush = Brush.verticalGradient(
        colors = listOf(
            MaterialTheme.colorScheme.background,
            MaterialTheme.colorScheme.surface,
            MaterialTheme.colorScheme.background,
        )
    )

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(bgBrush)
            .windowInsetsPadding(WindowInsets.safeDrawing)
            .padding(24.dp),
        contentAlignment = Alignment.Center,
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .widthIn(max = 520.dp)
                .verticalScroll(rememberScrollState()),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(20.dp),
        ) {
            Box(
                modifier = Modifier
                    .size(72.dp)
                    .clip(CircleShape)
                    .background(MaterialTheme.colorScheme.primaryContainer)
                    .border(
                        width = 1.dp,
                        color = MaterialTheme.colorScheme.primary.copy(alpha = 0.5f),
                        shape = CircleShape,
                    ),
                contentAlignment = Alignment.Center,
            ) {
                Icon(
                    imageVector = Icons.Filled.Memory,
                    contentDescription = stringResource(R.string.app_name),
                    tint = MaterialTheme.colorScheme.primary,
                    modifier = Modifier.size(36.dp),
                )
            }

            Column(
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Text(
                    text = stringResource(R.string.app_name),
                    style = MaterialTheme.typography.headlineSmall.copy(fontWeight = FontWeight.Bold),
                    color = MaterialTheme.colorScheme.onBackground,
                    textAlign = TextAlign.Center,
                )
                Text(
                    text = stringResource(R.string.perm_title),
                    style = MaterialTheme.typography.titleMedium,
                    color = MaterialTheme.colorScheme.secondary,
                    textAlign = TextAlign.Center,
                )
                Text(
                    text = stringResource(R.string.perm_subtitle),
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    textAlign = TextAlign.Center,
                    lineHeight = 22.sp,
                )
            }

            Card(
                modifier = Modifier.fillMaxWidth(),
                shape = RoundedCornerShape(20.dp),
                colors = CardDefaults.cardColors(
                    containerColor = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.65f),
                ),
            ) {
                Column(
                    modifier = Modifier.padding(16.dp),
                    verticalArrangement = Arrangement.spacedBy(14.dp),
                ) {
                    PermissionItemRow(
                        icon = Icons.Filled.CameraAlt,
                        title = stringResource(R.string.perm_camera_label),
                        description = stringResource(R.string.perm_camera_desc),
                        granted = cameraGranted,
                    )
                    PermissionItemRow(
                        icon = Icons.Filled.Mic,
                        title = stringResource(R.string.perm_mic_label),
                        description = stringResource(R.string.perm_mic_desc),
                        granted = audioGranted,
                    )
                }
            }

            if (hasRequestedOnce && (!cameraGranted || !audioGranted)) {
                Text(
                    text = stringResource(R.string.perm_denied_notice),
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.tertiary,
                    textAlign = TextAlign.Center,
                )
            }

            Column(
                modifier = Modifier.fillMaxWidth(),
                verticalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                Button(
                    onClick = onRequestPermissions,
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(52.dp)
                        .testTag("grant_permissions_button"),
                    shape = RoundedCornerShape(14.dp),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = MaterialTheme.colorScheme.primary,
                        contentColor = MaterialTheme.colorScheme.onPrimary,
                    ),
                ) {
                    Text(
                        text = stringResource(R.string.perm_grant_button),
                        fontWeight = FontWeight.SemiBold,
                    )
                }

                if (hasRequestedOnce && (!cameraGranted || !audioGranted)) {
                    OutlinedButton(
                        onClick = onOpenSettings,
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(48.dp)
                            .testTag("open_settings_button"),
                        shape = RoundedCornerShape(14.dp),
                    ) {
                        Icon(
                            imageVector = Icons.Filled.Settings,
                            contentDescription = null,
                            modifier = Modifier.size(18.dp),
                        )
                        Spacer(modifier = Modifier.width(8.dp))
                        Text(text = stringResource(R.string.perm_settings_button))
                    }
                }

                TextButton(
                    onClick = onContinueLimited,
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(48.dp)
                        .testTag("continue_limited_button"),
                ) {
                    Text(
                        text = stringResource(R.string.perm_continue_limited),
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
        }
    }
}

@Composable
private fun PermissionItemRow(
    icon: ImageVector,
    title: String,
    description: String,
    granted: Boolean,
) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        Box(
            modifier = Modifier
                .size(44.dp)
                .clip(RoundedCornerShape(12.dp))
                .background(
                    if (granted) MaterialTheme.colorScheme.primaryContainer
                    else MaterialTheme.colorScheme.surface
                ),
            contentAlignment = Alignment.Center,
        ) {
            Icon(
                imageVector = icon,
                contentDescription = title,
                tint = if (granted) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.secondary,
                modifier = Modifier.size(22.dp),
            )
        }

        Column(modifier = Modifier.weight(1f)) {
            Text(
                text = title,
                style = MaterialTheme.typography.titleSmall.copy(fontWeight = FontWeight.SemiBold),
                color = MaterialTheme.colorScheme.onSurface,
            )
            Text(
                text = description,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }

        Icon(
            imageVector = if (granted) Icons.Filled.CheckCircle else Icons.Outlined.RadioButtonUnchecked,
            contentDescription = if (granted) {
                stringResource(R.string.perm_status_granted)
            } else {
                stringResource(R.string.perm_status_needed)
            },
            tint = if (granted) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.outline,
            modifier = Modifier.size(22.dp),
        )
    }
}
