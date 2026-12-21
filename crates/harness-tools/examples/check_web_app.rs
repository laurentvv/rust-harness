//! Live browser check with a local-only fixture and no OS input.
use anyhow::{Result, ensure};
use harness_protocol::AppConfig;
use harness_tools::{
    BackgroundJobManager, FileTracker, SpillPolicy, ToolContext, worker_tool_registry,
};
use serde_json::json;
use std::sync::Arc;

#[tokio::main]
async fn main() -> Result<()> {
    let registry = worker_tool_registry(&AppConfig::load_global()?);
    let workspace = std::env::current_dir()?;
    let ctx = ToolContext {
        spill: SpillPolicy::new(&workspace, 100000),
        workspace,
        tracker: Arc::new(FileTracker::new()),
        bg_jobs: Arc::new(BackgroundJobManager::new()),
        checkpoint_sink: None,
        metadata_sink: None,
    };
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let url = format!("http://{}/", listener.local_addr()?);
    tokio::spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            tokio::spawn(async move {
                let mut buf = [0; 4096];
                if socket.read(&mut buf).await.is_err() {
                    return;
                }
                let body = r#"<title>Worker test</title><input id="field"><button id="submit">Confirm</button><p id="result"></p>
<script>
const show=()=>{ if(localStorage.getItem('value')==='worker'){
document.body.style.background='rgb(40,160,100)';
document.querySelector('#result').textContent='Confirmed';}};
document.querySelector('#submit').onclick=()=>{localStorage.setItem('value',document.querySelector('#field').value);show()};show();
</script>"#;
                let _ = socket.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len()).as_bytes()).await;
            });
        }
    });
    let tool = registry.get("web_app").unwrap();
    let call = async |args| tool.execute(args, &ctx).await;
    let before = call(json!({"action":"open","url":url})).await?;
    let other = worker_tool_registry(&AppConfig::default());
    let busy = other
        .get("web_app")
        .unwrap()
        .execute(json!({"action":"open","url":url}), &ctx)
        .await
        .unwrap_err();
    ensure!(busy.to_string().contains("profile is busy"));
    ensure!(!before.content.contains("Confirmed"));
    call(json!({"action":"type","selector":"#field","text":"worker"})).await?;
    let after = call(json!({"action":"click","selector":"#submit"})).await?;
    ensure!(
        after.content.contains("Confirmed"),
        "Click did not update the page"
    );
    let shot = call(json!({"action":"screenshot"})).await?;
    let image = image::open(shot.screenshot_path.unwrap())?.to_rgb8();
    ensure!(image.get_pixel(300, 300).0 == [40, 160, 100]);
    println!("Worker click, text input and rendered PNG verified");
    call(json!({"action":"close"})).await?;
    let reopened = call(json!({"action":"open","url":url})).await?;
    ensure!(
        reopened.content.contains("Confirmed"),
        "Profile did not persist"
    );
    call(json!({"action":"close"})).await?;
    println!("Profile persisted after restart");
    Ok(())
}
